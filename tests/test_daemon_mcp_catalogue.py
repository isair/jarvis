"""A bundled daemon restart uses the active MCP configuration."""

from types import SimpleNamespace

import pytest
from jarvis import daemon
from jarvis.tools import registry


@pytest.mark.unit
@pytest.mark.usefixtures("no_network")
@pytest.mark.parametrize("disabled_config", [None, {}], ids=["unset", "empty"])
def test_restart_without_servers_clears_the_previous_catalogue(
    mock_config, tmp_path, monkeypatch, capsys, disabled_config,
):
    mock_config.db_path = str(tmp_path / "owned.db")
    mock_config.location_enabled = False
    mock_config.dictation_enabled = False
    mock_config.use_stdin = True
    mock_config.mcps = {"fixture": {"command": "owned-mcp-fixture"}}
    discoveries = []

    class Client:
        def __init__(self, config):
            discoveries.append(list(config))

        def list_tools(self, server_name):
            assert server_name == "fixture"
            return [{"name": "clock", "description": "Look up a synthetic time."}]

    monkeypatch.setattr(registry, "_mcp_tools_cache", {})
    monkeypatch.setattr(registry, "_mcp_config_cache", {})
    monkeypatch.setattr(registry, "MCPClient", Client)
    monkeypatch.setattr(daemon, "load_settings", lambda: mock_config)
    monkeypatch.setattr(daemon, "_install_signal_handlers", lambda: None)
    monkeypatch.setattr(daemon, "VoiceListener", lambda *args, **kwargs: SimpleNamespace(
        start=lambda: None, stop=lambda: None, join=lambda **kwargs: None,
    ))
    monkeypatch.setattr(daemon, "create_tts_engine", lambda **kwargs: SimpleNamespace(
        enabled=False, stop=lambda: None,
    ))

    daemon._run_daemon(smoke_test=True)
    assert "SMOKE_TEST_INIT_OK" in capsys.readouterr().out
    assert list(registry.get_cached_mcp_tools()) == ["fixture__clock"]
    assert registry.is_mcp_cache_initialized()

    mock_config.mcps = disabled_config
    daemon._run_daemon(smoke_test=True)
    assert "SMOKE_TEST_INIT_OK" in capsys.readouterr().out
    assert registry.get_cached_mcp_tools() == {}
    assert not registry.is_mcp_cache_initialized()
    assert registry.refresh_mcp_tools(verbose=False) == ({}, {})
    assert discoveries == [["fixture"]]
