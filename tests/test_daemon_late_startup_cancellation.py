"""A delivered Stop prevents subsequent runtime stages from starting."""

import builtins
import time
from types import SimpleNamespace

import pytest

from jarvis import daemon
from jarvis.dictation import dictation_engine
from jarvis.memory.db import Database

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_network")]


@pytest.mark.parametrize("smoke_test", [False, True])
@pytest.mark.parametrize("stopped_at", [
    "prepare speech", "create speech", "start speech", "start tasks",
    "prepare voice", "create voice", "start voice", "import dictation",
    "create dictation", None,
])
def test_stop_blocks_later_daemon_startup_stages(
    monkeypatch, mock_config, tmp_path, capsys, stopped_at, smoke_test,
):
    stages = []
    closed = []

    def reached(stage):
        stages.append(stage)
        if stage == stopped_at:
            daemon.request_stop()

    def log_startup(message, **kwargs):
        if message.startswith("🔊 Initializing TTS engine"):
            reached("prepare speech")
        elif message.startswith("🎤 Preparing speech recognition"):
            reached("prepare voice")
        builtins.print(message, **kwargs)

    class OwnedDatabase(Database):
        def close(self):
            super().close()
            closed.append("database")

    def create_speech(**kwargs):
        reached("create speech")
        return SimpleNamespace(
            enabled=True,
            start=lambda: reached("start speech"),
            stop=lambda: closed.append("speech"),
        )

    def create_tasks(*args):
        reached("start tasks")
        return SimpleNamespace(shutdown=lambda **kwargs: closed.append("tasks"))

    def create_voice(*args):
        reached("create voice")
        return SimpleNamespace(
            start=lambda: reached("start voice"),
            stop=lambda: closed.append("voice"),
            join=lambda **kwargs: None,
            is_alive=lambda: False,
            transcribe_lock=object(),
        )

    original_import = builtins.__import__

    def import_dictation(name, namespace=None, locals=None, fromlist=(), level=0):
        module = original_import(name, namespace, locals, fromlist, level)
        if (level == 1 and name == "dictation.dictation_engine"
                and namespace is not None and namespace.get("__name__") == daemon.__name__):
            reached("import dictation")
        return module

    def create_dictation(**kwargs):
        reached("create dictation")
        return SimpleNamespace(
            start=lambda: reached("start dictation"),
            stop=lambda: closed.append("dictation"),
            _started=False,
        )

    mock_config.db_path = str(tmp_path / "owned.db")
    mock_config.location_enabled = False
    mock_config.dictation_enabled = True
    mock_config.mcps = {}
    monkeypatch.setenv("JARVIS_DAEMON_LOCK", str(tmp_path / "owned.lock"))
    monkeypatch.setattr(daemon.sys, "frozen", True, raising=False)
    for field in (
        "_global_cfg", "_global_db", "_global_dialogue_memory", "_global_task_manager",
        "_global_tts_engine", "_global_dictation_engine", "_global_voice_listener",
        "_warm_profile_graph_listener",
    ):
        monkeypatch.setattr(daemon, field, None)
    monkeypatch.setattr(daemon, "_global_stop_requested", False)
    monkeypatch.setattr(daemon, "print", log_startup, raising=False)
    monkeypatch.setattr(daemon, "load_settings", lambda: mock_config)
    monkeypatch.setattr(daemon, "Database", OwnedDatabase)
    monkeypatch.setattr(daemon, "_install_signal_handlers", lambda: None)
    monkeypatch.setattr(daemon, "_check_and_update_diary", lambda *args, **kwargs: None)
    monkeypatch.setattr("jarvis.tools.external.mcp_runtime.shutdown_runtime", lambda: None)
    monkeypatch.setattr(daemon, "create_tts_engine", create_speech)
    monkeypatch.setattr(daemon, "_create_task_service", create_tasks)
    monkeypatch.setattr(daemon, "VoiceListener", create_voice)
    monkeypatch.setattr(dictation_engine, "DictationEngine", create_dictation)
    monkeypatch.setattr(builtins, "__import__", import_dictation)
    monkeypatch.setattr(
        daemon, "time",
        SimpleNamespace(time=time.time, sleep=lambda _seconds: daemon.request_stop()),
    )

    if smoke_test and stopped_at is not None:
        with pytest.raises(RuntimeError, match="initialisation was cancelled"):
            daemon.main(smoke_test=True)
    else:
        daemon.main(smoke_test=smoke_test)

    assert ("SMOKE_TEST_INIT_OK" in capsys.readouterr().out) == (smoke_test and stopped_at is None)
    expected = [
        "prepare speech", "create speech", "start speech", "start tasks",
        "prepare voice", "create voice", "start voice", "import dictation",
        "create dictation", "start dictation",
    ]
    if stopped_at is not None:
        expected = expected[:expected.index(stopped_at) + 1]
    assert stages == expected, "The daemon started more services after receiving Stop"
    assert "database" in closed
    assert ("speech" in closed) == ("create speech" in expected)
    assert ("voice" in closed) == ("create voice" in expected)
    assert ("tasks" in closed) == ("start tasks" in expected)
    assert ("dictation" in closed) == ("create dictation" in expected)
