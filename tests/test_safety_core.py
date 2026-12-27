"""Adversarial tests for the central action-safety gate."""

import pytest

from jarvis.memory.conversation import DialogueMemory
from jarvis.reply.engine import run_reply_engine
from jarvis.safety import (
    RiskLevel,
    SafetySession,
    _is_confirmation,
    _is_decline,
    describe_action,
    get_safety_session,
)
from jarvis.tools.registry import run_tool_with_retries


class DummyCfg:
    def __init__(self):
        self.voice_debug = False
        self.mcps = {}
        self.skills_enabled = False
        self.llm_chat_model = "test"
        self.ollama_chat_model = "test"
        self.llm_chat_timeout_sec = 5.0
        self.location_enabled = False
        self.use_stdin = True
        self.web_search_enabled = False


def _run(cfg, args, session=None, token=None):
    return run_tool_with_retries(
        db=None,
        cfg=cfg,
        tool_name="localFiles",
        tool_args=args,
        system_prompt="",
        original_prompt="",
        redacted_text="",
        max_retries=0,
        safety_session=session,
        confirmation_token=token,
    )


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    from jarvis.tools.builtin import local_files

    expanduser = local_files.os.path.expanduser
    monkeypatch.setattr(
        local_files.os.path,
        "expanduser",
        lambda path: str(tmp_path) if path == "~" else expanduser(path),
    )
    return tmp_path


def test_confirmation_phrases_are_strict():
    assert _is_confirmation("ja")
    assert _is_confirmation("ja, mach das")
    assert _is_confirmation("Okay, mach den Vorgang bitte")
    assert _is_confirmation("bestätige")
    assert _is_confirmation("do it")
    assert not _is_confirmation("praxis mal mahnt zwei")
    assert not _is_confirmation("ja, und schalt das Licht aus")
    assert not _is_confirmation("ich bin ja")
    assert _is_decline("nein")
    assert _is_decline("nee, danke")
    assert not _is_decline("nein, mach stattdessen X")
    assert not _is_decline("praxis mal mahnt zwei")


def test_direct_critical_call_without_session_is_not_executed(isolated_home):
    cfg = DummyCfg()
    target = isolated_home / "direct.txt"
    target.write_text("direct", encoding="utf-8")

    # No conversation session: the execution layer must still deny the
    # destructive call instead of relying on a chat-side check.
    blocked = _run(cfg, {"operation": "delete", "path": str(target)})
    assert blocked.success is False
    assert blocked.result_metadata["safety"] == "confirm_required"
    assert target.exists()


def test_confirmation_is_bound_to_exact_arguments(isolated_home):
    cfg = DummyCfg()
    target = isolated_home / "bound.txt"
    target.write_text("bound", encoding="utf-8")
    session = SafetySession()
    args = {"operation": "delete", "path": str(target)}

    blocked = _run(cfg, args, session)
    assert blocked.result_metadata["safety"] == "confirm_required"
    pending = session.pending
    assert pending is not None

    changed = dict(args)
    changed["path"] = str(isolated_home / "other.txt")
    mismatched = _run(cfg, changed, session, token=pending.token)
    assert mismatched.success is False
    assert mismatched.result_metadata["safety"] == "mismatch"
    assert target.exists()

    # The original token still works for the originally proposed arguments.
    confirmed = _run(cfg, args, session, token=pending.token)
    assert confirmed.success is True
    assert not target.exists()


def test_critical_delete_requires_bound_confirmation(isolated_home):
    cfg = DummyCfg()
    target = isolated_home / "report.txt"
    target.write_text("secret", encoding="utf-8")
    args = {"operation": "delete", "path": str(target)}
    session = SafetySession()

    blocked = _run(cfg, args, session)
    assert blocked.success is False
    assert blocked.result_metadata["safety"] == "confirm_required"
    assert target.exists()
    pending = session.pending
    assert pending is not None
    assert pending.tool_name == "localFiles"
    assert pending.arguments == args
    assert describe_action(pending.tool_name, pending.arguments).startswith("Datei")

    # A different call cannot use the pending token, and cannot replace it.
    different = _run(cfg, {"operation": "read", "path": str(target)}, session)
    assert different.success is False
    assert different.result_metadata["safety"] == "confirm_pending"
    assert target.exists()

    wrong_token = _run(cfg, args, session, token="not-the-token")
    assert wrong_token.success is False
    assert wrong_token.result_metadata["safety"] == "mismatch"
    assert target.exists()

    # The exact token consumes the pending action and executes once.
    confirmed = _run(cfg, args, session, token=pending.token)
    assert confirmed.success is True
    assert not target.exists()
    assert session.pending is None

    # Single use: the old token cannot authorize a second deletion.
    second = isolated_home / "second.txt"
    second.write_text("again", encoding="utf-8")
    second_args = {"operation": "delete", "path": str(second)}
    reused = _run(cfg, second_args, session, token=pending.token)
    assert reused.success is False
    assert reused.result_metadata["safety"] == "confirm_required"
    assert second.exists()


def test_new_write_and_append_are_not_critical(isolated_home):
    cfg = DummyCfg()
    session = SafetySession()
    new_file = isolated_home / "new.txt"
    created = _run(
        cfg,
        {"operation": "write", "path": str(new_file), "content": "abc"},
        session,
    )
    assert created.success is True
    assert session.pending is None

    appended = _run(
        cfg,
        {"operation": "append", "path": str(new_file), "content": "def"},
        session,
    )
    assert appended.success is True
    assert new_file.read_text(encoding="utf-8") == "abcdef"

    # Overwriting an existing file is a separate, critical operation.
    overwrite = _run(
        cfg,
        {"operation": "write", "path": str(new_file), "content": "XYZ"},
        session,
    )
    assert overwrite.success is False
    assert overwrite.result_metadata["safety"] == "confirm_required"
    assert new_file.read_text(encoding="utf-8") == "abcdef"


def test_expired_confirmation_is_rejected(isolated_home):
    cfg = DummyCfg()
    target = isolated_home / "old.txt"
    target.write_text("old", encoding="utf-8")
    now = [1000.0]
    session = SafetySession(timeout_sec=5.0, clock=lambda: now[0])
    args = {"operation": "delete", "path": str(target)}

    blocked = _run(cfg, args, session)
    assert blocked.result_metadata["safety"] == "confirm_required"
    pending = session.pending
    assert pending is not None

    now[0] += 6.0
    expired = _run(cfg, args, session, token=pending.token)
    assert expired.success is False
    assert expired.result_metadata["safety"] == "expired"
    assert target.exists()
    assert session.pending is None


def test_turn_resolution_clears_pending_on_new_or_ambiguous_input():
    session = SafetySession()
    ok, _, pending = session.reserve("localFiles", {"operation": "delete", "path": "x"})
    assert ok and pending is not None

    resolved = session.handle_turn("ja, und schalt das Licht aus")
    assert resolved.status == "none"
    assert session.pending is None

    ok, _, pending = session.reserve("localFiles", {"operation": "delete", "path": "y"})
    assert ok and pending is not None
    resolved = session.handle_turn("praxis mal mahnt zwei")
    assert resolved.status == "none"
    assert session.pending is None

    ok, _, pending = session.reserve("localFiles", {"operation": "delete", "path": "z"})
    assert ok and pending is not None
    resolved = session.handle_turn("nein")
    assert resolved.status == "declined"
    assert resolved.pending is pending
    assert session.pending is None


def test_engine_executes_only_after_explicit_confirmation(
    monkeypatch, tmp_path, dialogue_memory, mock_config
):
    from jarvis.tools.builtin import local_files

    expanduser = local_files.os.path.expanduser
    monkeypatch.setattr(
        local_files.os.path,
        "expanduser",
        lambda path: str(tmp_path) if path == "~" else expanduser(path),
    )
    target = tmp_path / "delete-me.txt"
    target.write_text("destroy me", encoding="utf-8")
    cfg = mock_config
    safety = get_safety_session(dialogue_memory)

    blocked = _run(
        cfg,
        {"operation": "delete", "path": str(target)},
        safety,
    )
    assert blocked.result_metadata["safety"] == "confirm_required"
    assert target.exists()

    def forbidden(*args, **kwargs):
        pytest.fail("LLM must not run while waiting for confirmation")

    monkeypatch.setattr("jarvis.reply.engine.chat_with_messages", forbidden)
    reply = run_reply_engine(
        db=None,
        cfg=cfg,
        tts=None,
        text="ja",
        language="de",
        dialogue_memory=dialogue_memory,
        quiet=True,
    )
    assert reply is not None
    assert "Erledigt" in reply
    assert not target.exists()


def test_engine_declines_without_deleting(
    monkeypatch, tmp_path, dialogue_memory, mock_config
):
    from jarvis.tools.builtin import local_files

    expanduser = local_files.os.path.expanduser
    monkeypatch.setattr(
        local_files.os.path,
        "expanduser",
        lambda path: str(tmp_path) if path == "~" else expanduser(path),
    )
    target = tmp_path / "keep-me.txt"
    target.write_text("keep", encoding="utf-8")
    cfg = mock_config
    safety = get_safety_session(dialogue_memory)

    blocked = _run(
        cfg,
        {"operation": "delete", "path": str(target)},
        safety,
    )
    assert blocked.result_metadata["safety"] == "confirm_required"

    def forbidden(*args, **kwargs):
        pytest.fail("LLM must not run while a confirmation is declined")

    monkeypatch.setattr("jarvis.reply.engine.chat_with_messages", forbidden)
    reply = run_reply_engine(
        db=None,
        cfg=cfg,
        tts=None,
        text="nein",
        language="de",
        dialogue_memory=dialogue_memory,
        quiet=True,
    )
    assert "nichts ausgeführt" in reply
    assert target.exists()


def test_dialogue_memory_reset_clears_pending_confirmation():
    memory = DialogueMemory()
    safety = get_safety_session(memory)
    assert safety.reserve("localFiles", {"operation": "delete", "path": "x"})[0]
    assert safety.pending is not None

    memory.clear()
    assert get_safety_session(memory).pending is None

    assert get_safety_session(memory).reserve(
        "localFiles", {"operation": "delete", "path": "y"}
    )[0]
    memory.set_messages([{"role": "user", "content": "hello"}])
    assert get_safety_session(memory).pending is None

    assert get_safety_session(memory).reserve(
        "localFiles", {"operation": "delete", "path": "z"}
    )[0]
    memory.add_message("user", "please confirm")
    assert memory.rewind_before_user_message(1) is True
    assert get_safety_session(memory).pending is None


def test_unknown_mcp_tool_requires_confirmation(monkeypatch):
    from jarvis.tools import registry

    class Cfg(DummyCfg):
        def __init__(self):
            super().__init__()
            self.mcps = {"test-server": {"command": "fake"}}

    class Client:
        def __init__(self, config):
            pass

        def invoke_tool(self, server_name, tool_name, arguments):
            return {"text": "should not run", "isError": False}

    monkeypatch.setattr(registry, "MCPClient", Client)
    cfg = Cfg()
    session = SafetySession()
    args = {"path": "/tmp/should-not-run"}

    blocked = run_tool_with_retries(
        db=None,
        cfg=cfg,
        tool_name="test-server__destructive",
        tool_args=args,
        system_prompt="",
        original_prompt="",
        redacted_text="",
        max_retries=0,
        safety_session=session,
    )
    assert blocked.success is False
    assert blocked.result_metadata["safety"] == "confirm_required"

    pending = session.pending
    assert pending is not None
    assert pending.tool_name == "test-server__destructive"
    confirmed = run_tool_with_retries(
        db=None,
        cfg=cfg,
        tool_name="test-server__destructive",
        tool_args=args,
        system_prompt="",
        original_prompt="",
        redacted_text="",
        max_retries=0,
        safety_session=session,
        confirmation_token=pending.token,
    )
    assert confirmed.success is True
    assert confirmed.reply_text == "should not run"