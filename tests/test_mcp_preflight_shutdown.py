"""Daemon stop and command delivery while a stdio server is discovering tools."""

import os
import sys
import time
from threading import Event, Thread
from types import SimpleNamespace

import pytest
import psutil
from jarvis import daemon
from jarvis.daemon_lock import acquire_daemon_lock, release_daemon_lock
from jarvis.tools import registry
from jarvis.tools.builtin import timer
from jarvis.tools.external import mcp_runtime

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures('no_network')]

SERVER = r'''import json
import os
from pathlib import Path
import sys
import time

root = Path(sys.argv[1])
phase = sys.argv[2]
(root / "pid").write_text(str(os.getpid()), encoding="ascii")
for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    method = message["method"]
    if method == phase:
        (root / "waiting").touch()
        deadline = time.monotonic() + 20
        while not (root / "release").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
    if method == "initialize":
        result = {"protocolVersion": message["params"]["protocolVersion"], "capabilities": {"tools": {}},
                  "serverInfo": {"name": "owned-discovery", "version": "1"}}
    elif method == "tools/list":
        result = {"tools": []}
    else:
        raise AssertionError(method)
    print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}), flush=True)
'''


@pytest.mark.parametrize('phase', ['initialize', 'tools/list'])
@pytest.mark.parametrize('delivery', ['bundled', 'stdin_eof', 'stdin_shutdown', 'stdin_queued'])
def test_stop_during_owned_stdio_discovery(tmp_path, mock_config, monkeypatch, phase, delivery):
    mock_config.db_path = str(tmp_path / 'owned.db')
    mock_config.location_enabled = False
    mock_config.dictation_enabled = False
    mock_config.use_stdin = True
    pending = tmp_path / 'pending'
    next_server = tmp_path / 'next'
    pending.mkdir()
    next_server.mkdir()
    mock_config.mcps = {
        'owned': {'command': sys.executable, 'args': ['-I', '-c', SERVER, str(pending), phase]},
        'next': {'command': sys.executable, 'args': ['-I', '-c', SERVER, str(next_server), 'ready']},
    }

    for name in (
        '_global_cfg', '_global_db', '_global_dialogue_memory', '_global_voice_listener',
        '_global_tts_engine', '_global_dictation_engine', '_global_task_manager',
        '_warm_profile_graph_listener', '_chat_cancel_event',
    ):
        monkeypatch.setattr(daemon, name, None)
    monkeypatch.setattr(daemon, '_global_stop_requested', False)
    monkeypatch.setattr(registry, '_mcp_config_cache', {})
    monkeypatch.setattr(registry, '_mcp_tools_cache', {})
    monkeypatch.setattr(mcp_runtime, '_runtime', None)
    monkeypatch.setattr(timer, '_manager_instance', None)
    monkeypatch.setattr(timer, '_alarm_registry_instance', timer.AlarmRegistry())
    monkeypatch.setattr(daemon, 'load_settings', lambda: mock_config)
    monkeypatch.setattr(daemon, '_install_signal_handlers', lambda: None)
    monkeypatch.setattr(daemon, '_check_and_update_diary', lambda *a, **kw: None)
    monkeypatch.setattr(daemon, '_create_task_service', lambda *a, **kw: None)
    monkeypatch.setattr(daemon, 'create_tts_engine', lambda **kw: SimpleNamespace(
        enabled=False, stop=lambda: None,
    ))
    voice_started = []
    monkeypatch.setattr(daemon, 'VoiceListener', lambda *a, **kw: SimpleNamespace(
        start=lambda: voice_started.append(True), stop=lambda: None,
        join=lambda **kw: None, is_alive=lambda: False,
    ))
    received = []
    read_request, handled_requests = Event(), Event()

    def record(command):
        received.append((command, bool(voice_started)))
        if len(received) == 2:
            handled_requests.set()

    if delivery == 'bundled':
        reader = writer = None
        monkeypatch.delenv('JARVIS_STDIN_IPC', raising=False)
    else:
        read_fd, write_fd = os.pipe()
        reader = os.fdopen(read_fd, 'r', encoding='utf-8')
        writer = os.fdopen(write_fd, 'w', encoding='utf-8')
        def read_stdin():
            line = reader.readline()
            if line.startswith(daemon.CHAT_QUERY_IPC_PREFIX):
                read_request.set()
            return line

        monkeypatch.setattr(daemon.sys, 'stdin', SimpleNamespace(readline=read_stdin))
        monkeypatch.setenv('JARVIS_STDIN_IPC', '1')
        monkeypatch.setattr(daemon, 'submit_text_query', lambda text, **_: record(text))
        monkeypatch.setattr(daemon, 'cancel_active_chat_query', lambda: record('cancel'))
    failures = []

    def run_daemon():
        try:
            daemon.main()
        except BaseException as exc:
            failures.append(exc)

    owner = Thread(target=run_daemon, daemon=True)
    child = None
    owner.start()
    try:
        deadline = time.monotonic() + 6
        while not (pending / 'waiting').exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert (pending / 'waiting').exists(), 'Owned server never reached the test phase'
        child = psutil.Process(int((pending / 'pid').read_text(encoding='ascii')))
        assert child.ppid() == os.getpid()
        if writer is not None:
            writer.write(f'{daemon.CHAT_QUERY_IPC_PREFIX}{{"text":"owned query"}}\n')
            writer.flush()
            assert read_request.wait(2), 'The subprocess reader was absent during discovery'
            assert not received, 'The daemon dispatched commands before its owners were ready'
        if delivery == 'stdin_eof':
            writer.close()
        elif delivery == 'stdin_shutdown':
            writer.write('SHUTDOWN\n')
            writer.flush()
        elif delivery == 'stdin_queued':
            writer.write(f'{daemon.CHAT_CANCEL_IPC_PREFIX}\n')
            writer.flush()
            (pending / 'release').touch()
            assert handled_requests.wait(5), 'The daemon did not replay its queued commands'
            assert received == [('owned query', True), ('cancel', True)]
            writer.close()
        else:
            daemon.request_stop()
        owner.join(5)
        assert not owner.is_alive(), 'The daemon still waits for the owned MCP server after Stop'
        assert not child.is_running(), 'The daemon stopped before reaping its owned server'
        if delivery != 'stdin_queued':
            assert not (next_server / 'pid').exists(), 'The daemon started the next MCP server after Stop'
            assert not voice_started, 'The daemon started voice after Stop'
            assert not received, 'Shutdown dispatched a command buffered during startup'
        assert not failures
        lock = acquire_daemon_lock()
        assert lock is not None, 'Cancelled startup still holds the instance lock'
        release_daemon_lock(lock)
    finally:
        (pending / 'release').touch()
        if writer is not None and not writer.closed:
            writer.close()
        daemon.request_stop()
        owner.join(8)
        if reader is not None:
            reader.close()
        mcp_runtime.shutdown_runtime()
        assert not owner.is_alive(), 'The owned baseline did not drain after release'
        if child is not None:
            assert not child.is_running()
        assert not failures
