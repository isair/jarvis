"""A bundled daemon restart uses the active MCP configuration."""

import sys
from types import SimpleNamespace

import psutil
import pytest
from jarvis import daemon
from jarvis.tools import registry
from jarvis.tools.builtin import timer
from jarvis.tools.external import mcp_runtime


pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_network")]


@pytest.fixture
def restart_config(mock_config, tmp_path, monkeypatch):
    mock_config.db_path = str(tmp_path / "owned.db")
    mock_config.location_enabled = False
    mock_config.dictation_enabled = False
    mock_config.use_stdin = True

    for name in (
        "_global_cfg", "_global_db", "_global_dialogue_memory", "_global_voice_listener",
        "_global_tts_engine", "_global_dictation_engine", "_global_task_manager",
        "_warm_profile_graph_listener",
    ):
        monkeypatch.setattr(daemon, name, None)
    monkeypatch.setattr(daemon, "_global_stop_requested", False)
    monkeypatch.setattr(timer, "_manager_instance", None)
    monkeypatch.setattr(registry, "_mcp_tools_cache", {})
    monkeypatch.setattr(registry, "_mcp_config_cache", {})
    monkeypatch.setattr(daemon, "load_settings", lambda: mock_config)
    monkeypatch.setattr(daemon, "_install_signal_handlers", lambda: None)
    monkeypatch.setattr(daemon, "VoiceListener", lambda *args, **kwargs: SimpleNamespace(
        start=lambda: None, stop=lambda: None, join=lambda **kwargs: None,
    ))
    monkeypatch.setattr(daemon, "create_tts_engine", lambda **kwargs: SimpleNamespace(
        enabled=False, stop=lambda: None,
    ))
    return mock_config


@pytest.mark.parametrize("disabled_config", [None, {}], ids=["unset", "empty"])
def test_restart_without_servers_clears_the_previous_catalogue(
    restart_config, monkeypatch, capsys, disabled_config,
):
    restart_config.mcps = {"fixture": {"command": "owned-mcp-fixture"}}
    discoveries = []

    class Client:
        def __init__(self, config):
            discoveries.append(list(config))

        def list_tools(self, server_name):
            assert server_name == "fixture"
            return [{"name": "clock", "description": "Look up a synthetic time."}]

    monkeypatch.setattr(registry, "MCPClient", Client)

    daemon.main(smoke_test=True)
    assert "SMOKE_TEST_INIT_OK" in capsys.readouterr().out
    assert list(registry.get_cached_mcp_tools()) == ["fixture__clock"]
    assert registry.is_mcp_cache_initialized()

    restart_config.mcps = disabled_config
    daemon.main(smoke_test=True)
    assert "SMOKE_TEST_INIT_OK" in capsys.readouterr().out
    assert registry.get_cached_mcp_tools() == {}
    assert not registry.is_mcp_cache_initialized()
    assert registry.refresh_mcp_tools(verbose=False) == ({}, {})
    assert discoveries == [["fixture"]]


def test_failed_start_reaps_the_discovered_mcp_server(restart_config, tmp_path, monkeypatch):
    marker = tmp_path / "server-pid.txt"
    script = r'''import json
import os
from pathlib import Path
import sys

Path(sys.argv[1]).write_text(str(os.getpid()))
for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    if message["method"] == "initialize":
        result = {
            "protocolVersion": message["params"]["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "owned-restart-probe", "version": "1"},
        }
    elif message["method"] == "tools/list":
        result = {"tools": [{"name": "clock", "inputSchema": {"type": "object"}}]}
    else:
        raise AssertionError(message["method"])
    print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}), flush=True)
'''
    restart_config.mcps = {
        "fixture": {"command": sys.executable, "args": ["-I", "-c", script, str(marker)]},
    }
    monkeypatch.setattr(mcp_runtime, "_runtime", None)
    server = None

    def fail_after_discovery(**kwargs):
        nonlocal server
        assert list(registry.get_cached_mcp_tools()) == ["fixture__clock"]
        server = psutil.Process(int(marker.read_text()))
        assert server.is_running()
        raise RuntimeError("owned startup failure")

    monkeypatch.setattr(daemon, "DialogueMemory", fail_after_discovery)
    try:
        with pytest.raises(RuntimeError, match="owned startup failure"):
            daemon.main(smoke_test=True)
        assert server is not None
        assert not server.is_running()
        assert registry.get_cached_mcp_tools() == {}
        assert registry.refresh_mcp_tools(verbose=False) == ({}, {})
    finally:
        mcp_runtime.shutdown_runtime()
        if daemon._global_db is not None:
            daemon._global_db.close()
