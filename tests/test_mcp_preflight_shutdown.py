"""Bundled daemon stop while a configured stdio server is discovering tools."""

import os
import sys
import time
from concurrent.futures import CancelledError
from threading import Thread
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
def test_stop_during_owned_stdio_discovery(tmp_path, mock_config, monkeypatch, phase):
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
    monkeypatch.setattr(registry, '_mcp_config_cache', {'retired': {'command': 'retired'}})
    monkeypatch.setattr(registry, '_mcp_tools_cache', {
        'retired__tool': registry.ToolSpec('retired__tool', 'Owned retired tool'),
    })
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
    monkeypatch.delenv('JARVIS_STDIN_IPC', raising=False)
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
        daemon.request_stop()
        owner.join(5)
        assert not owner.is_alive(), 'The daemon still waits for the owned MCP server after Stop'
        assert not child.is_running(), 'The daemon stopped before reaping its owned server'
        assert not (next_server / 'pid').exists(), 'The daemon started the next MCP server after Stop'
        assert not voice_started, 'The daemon started voice after Stop'
        assert not failures
        assert registry.get_cached_mcp_tools() == {}
        assert not registry.is_mcp_cache_initialized()
        lock = acquire_daemon_lock()
        assert lock is not None, 'Cancelled startup still holds the instance lock'
        release_daemon_lock(lock)
    finally:
        (pending / 'release').touch()
        daemon.request_stop()
        owner.join(8)
        mcp_runtime.shutdown_runtime()
        assert not owner.is_alive(), 'The owned baseline did not drain after release'
        if child is not None:
            assert not child.is_running()
        assert not failures



def test_cancelled_discovery_does_not_publish_a_completed_catalogue(monkeypatch):
    monkeypatch.setattr(registry, '_mcp_config_cache', {})
    monkeypatch.setattr(registry, '_mcp_tools_cache', {})
    stopped = False

    def discover(config, *, stop_requested):
        nonlocal stopped
        assert config == {'owned': {'command': 'owned'}}
        stopped = True
        return {'owned__late': registry.ToolSpec('owned__late', 'Owned result')}, {}

    monkeypatch.setattr(registry, 'discover_mcp_tools', discover)
    with pytest.raises(CancelledError):
        registry.initialize_mcp_tools({'owned': {'command': 'owned'}}, stop_requested=lambda: stopped)
    assert registry.get_cached_mcp_tools() == {}
    assert not registry.is_mcp_cache_initialized()
