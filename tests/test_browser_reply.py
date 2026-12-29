import threading

from jarvis.tools.builtin.browser import browser_session, controls
from jarvis.tools.registry import (
    available_builtin_tools,
    generate_tools_description,
    generate_tools_json_schema,
    run_tool_with_retries,
)


def invoke(event=None):
    return run_tool_with_retries(None, None, "browser", {}, "", "", "inspect", cancel_event=event)


def test_browser_requires_live_scope_and_only_opens_once():
    assert "browser" not in available_builtin_tools(None)
    assert not invoke().success
    with browser_session(object(), approve=lambda *_: False):
        assert "browser" in available_builtin_tools(None)
        assert "browser" in generate_tools_description(["browser"])
        assert (
            generate_tools_json_schema(["browser"])[0]["function"]["parameters"]["required"] == []
        )
        cancelled = threading.Event()
        cancelled.set()
        assert not invoke(cancelled).success
        assert invoke().success
        assert not invoke().success
    assert not invoke().success
    assert "browser" not in available_builtin_tools(None)


def test_menu_uses_visible_unique_controls_and_avoids_loops():
    page = (
        '- heading "Menu"\n- button "Jo"\n- button "Jon"\n- button "Pay" [disabled]\n- link "Next"'
    )
    choices = controls(page, [])
    assert list(choices) == ["click e1 Jo", "click e2 Jon", "click e3 Next"]
    assert "click e1 Jo" not in controls(page, [(page, choices["click e1 Jo"], "")])
    assert not controls('- button "Same"\n- button "Same"', [])


def test_model_query_cannot_replace_the_attached_request():
    with browser_session(object(), approve=lambda *_: False):
        attempt = run_tool_with_retries(
            None, None, "browser", {"query": "untrusted replacement"}, "", "", "inspect"
        )
        assert attempt.success
        assert "replacement" not in attempt.reply_text


def test_screen_and_menu_identify_the_same_control():
    from jarvis.tools.builtin.browser import describe

    page = '- heading "Menu"\n- button "Jo"\n- button "Jon"'
    assert describe(page, controls(page, [])) == page.replace('"Jo"', '"Jo" [e1]').replace(
        '"Jon"', '"Jon" [e2]'
    )


def test_one_request_cannot_discard_a_receipt_by_reopening_the_page(
    monkeypatch, mock_config, db, dialogue_memory
):
    from jarvis.reply import browser, engine
    from jarvis.tools.types import ToolExecutionResult

    mock_config.llm_chat_model = "gemma4:e2b"
    mock_config.tool_result_digest_enabled = False
    monkeypatch.setattr(engine, "select_tools", lambda **kwargs: ["browser", "stop"])
    monkeypatch.setattr(
        engine,
        "plan_query",
        lambda **kwargs: ["browser open", "browser save", "Reply to the user."],
    )
    monkeypatch.setattr(engine, "_resolve_plan_step", lambda **kwargs: ("browser", {}))
    monkeypatch.setattr(
        browser,
        "run_browser_steps",
        lambda *args: ToolExecutionResult(True, "Draft committed to Jo."),
    )
    monkeypatch.setattr(engine, "render_written_reply", lambda cfg, query, reply, **kwargs: reply)
    monkeypatch.setattr(
        engine,
        "chat_with_messages",
        lambda **kwargs: {"message": {"content": "No unused session."}},
    )
    with browser_session(object(), approve=lambda *_: False):
        answer = engine.run_reply_engine(
            db, mock_config, None, "Save a draft for Jo.", dialogue_memory
        )
    assert answer == "Draft committed to Jo."


def test_attached_page_rejects_unrelated_tools_even_before_navigation():
    with browser_session(object(), approve=lambda *_: False):
        result = run_tool_with_retries(None, None, "getTime", {}, "", "", "inspect")
        assert not result.success
        assert "browser" in result.error_message.lower()


def test_browser_snapshot_excludes_sensitive_fields_and_supports_cancellation():
    from jarvis.tools.builtin.browser import BrowserSession, Control

    class Page:
        url = "about:blank"
        def locator(self, selector):
            return self

        @property
        def first(self):
            return self

        def wait_for(self, **kwargs):
            pass

        def count(self):
            return 0

        def aria_snapshot(self, **kwargs):
            return '- heading "email me@somewhere.example"'

    session = BrowserSession(Page(), lambda *_: True, lambda _: ("continue", None), None)
    assert "me@somewhere.example" not in session.snapshot()
    event = threading.Event()
    event.set()
    assert session.act(session.snapshot(), Control("button", "Next"), "", event)[0] == "denied"


def test_skipping_an_attached_page_cannot_claim_success(
    monkeypatch, mock_config, db, dialogue_memory
):
    from jarvis.reply import engine

    monkeypatch.setattr(engine, "select_tools", lambda **kwargs: ["stop"])
    monkeypatch.setattr(engine, "plan_query", lambda **kwargs: ["Reply to the user."])
    monkeypatch.setattr(
        engine,
        "chat_with_messages",
        lambda **kwargs: {"message": {"content": "I saved the draft."}},
    )
    with browser_session(object(), approve=lambda *_: False):
        reply = engine.run_reply_engine(db, mock_config, None, "Save my draft", dialogue_memory)
    assert "saved" not in reply
    assert "browser" in reply.lower()


def test_attached_browser_plan_cannot_turn_page_steps_into_new_tools(
    monkeypatch, mock_config, db, dialogue_memory
):
    from jarvis.reply import browser, engine
    from jarvis.tools.types import ToolExecutionResult

    mock_config.llm_chat_model = "gemma4:e4b"
    mock_config.tool_result_digest_enabled = False
    monkeypatch.setattr(engine, "select_tools", lambda **kwargs: ["browser", "stop"])
    monkeypatch.setattr(
        engine,
        "plan_query",
        lambda **kwargs: [
            "browser.openUrl url='attached website'",
            "browser.read status",
            "Reply to the user.",
        ],
    )
    monkeypatch.setattr(
        engine,
        "_resolve_plan_step",
        lambda next_step_text, **kwargs: ("browser", {}) if next_step_text == "browser" else None,
    )
    monkeypatch.setattr(
        browser, "run_browser_steps", lambda *args: ToolExecutionResult(True, "Escalated")
    )
    monkeypatch.setattr(engine, "render_written_reply", lambda cfg, query, reply, **kwargs: reply)
    monkeypatch.setattr(
        engine,
        "chat_with_messages",
        lambda **kwargs: {"message": {"content": "I cannot find the tool."}},
    )
    with browser_session(object(), approve=lambda *_: False):
        answer = engine.run_reply_engine(db, mock_config, None, "Check the ticket", dialogue_memory)
    assert answer == "Escalated"
