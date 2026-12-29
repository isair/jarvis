import threading
from dataclasses import replace

import pytest

from jarvis.browser_host import Panel, public_https, requested_url
from jarvis.config import load_settings


def test_only_enabled_foreground_url_starts_browser():
    cfg = load_settings()
    goal = "https://example.org/ read heading"
    assert not requested_url(cfg, goal, "chat")
    cfg = replace(cfg, browser_enabled=True)
    for source in ("voice", "chat"):
        assert requested_url(cfg, goal, source) == "https://example.org/"
    assert not requested_url(cfg, goal, None)
    assert not requested_url(cfg, "describe " + goal, "chat")
    assert not requested_url(cfg, goal + " https://other.org/", "chat")


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://example.org/",
        "https://127.0.0.1/",
        "https://[::1]/",
        "https://user:pass@example.org/",
        "https://localhost/",
        "https://bad\\@example.org/",
    ],
)
def test_browser_rejects_unsafe_urls(url):
    assert not public_https(url)


def test_permission_is_single_use_and_takeover_is_terminal(tmp_path):
    panel = Panel(tmp_path, threading.Event())
    panel.show("working")
    old = panel.token

    def decide():
        if panel.token != old:
            (tmp_path / (old + ".allow")).touch()
            (tmp_path / "manual").touch()

    assert not panel.ask("Submit", decide)
    assert panel.manual
    assert not panel.ask("Retry", lambda: pytest.fail("must not ask again"))


def test_cancelled_approval_never_runs(tmp_path):
    stop = threading.Event()
    panel = Panel(tmp_path, stop)

    def decide():
        (tmp_path / (panel.token + ".allow")).touch()
        stop.set()

    assert not panel.ask("Submit", decide)


def test_desktop_controls_approve_once_then_transfer(tmp_path, qapp):
    from PyQt6.QtWidgets import QPushButton

    from desktop_app.browser_controls import BrowserControls

    folder = tmp_path / "session"
    folder.mkdir()
    panel = Panel(folder, None)
    controls = BrowserControls(tmp_path)

    def click(name):
        controls.poll()
        buttons = controls.findChildren(QPushButton)
        next(b for b in buttons if b.text() == name and b.isVisible()).click()

    assert panel.ask("<b>untrusted</b>", lambda: click("Allow once"))
    assert not panel.ask("Pay", lambda: click("Take over"))
    assert panel.manual
    panel.show("manual")
    click("Finish")
    assert panel.stopped
    controls.hide()


def test_missing_chromium_needs_explicit_permission(tmp_path):
    from jarvis.browser_host import ensure_chromium

    panel = Panel(tmp_path, None)

    def deny():
        (tmp_path / "stop").touch()

    with pytest.raises(InterruptedError):
        ensure_chromium(tmp_path / "missing", panel, deny)


def test_language_selection_uses_only_the_desktop_instruction():
    from jarvis.tools.builtin.browser import browser_goal, browser_session

    text = "https://www.scrapethissite.com/pages/ What sport is mentioned?"
    assert browser_goal(text) == text
    with browser_session(None, approve=lambda *_: False) as session:
        assert browser_goal(text) == text
        session.desktop = True
        assert browser_goal(text) == "What sport is mentioned?"


def test_action_confirmation_shows_origin_target_and_literal_text(tmp_path, qapp):
    from desktop_app.browser_controls import BrowserControls

    folder = tmp_path / "session"
    folder.mkdir()
    panel = Panel(folder, None)
    controls = BrowserControls(tmp_path)
    panel.show(
        "confirm",
        {"Page": "https://example.org/", "Fill": "Address", "Value": "<b>test</b>\nAllow"},
    )
    controls.poll()
    text = controls.details.toPlainText()
    assert "https://example.org/" in text and "Fill" in text and "Address" in text
    assert "<b>test</b>\\nAllow" in text
    controls.close()


def test_remote_provider_rejected_before_opening_browser():
    from jarvis.browser_host import desktop_session

    cfg = replace(load_settings(), llm_provider="ollama", ollama_base_url="https://remote.invalid")
    with (
        pytest.raises(ValueError, match="Local model"),
        desktop_session(cfg, "https://example.org/", None, None),
    ):
        pytest.fail("Remote models must not receive the page")


def test_confirmation_expires_without_authority(tmp_path, monkeypatch):
    panel = Panel(tmp_path, None)
    clock = iter([0, 91])
    monkeypatch.setattr("jarvis.browser_host.time.monotonic", lambda: next(clock))
    assert not panel.ask("Send", lambda: pytest.fail("expired"))


def test_sensitive_fields_and_writes_require_confirmation_even_if_model_says_routine(monkeypatch):
    from jarvis.reply import browser
    from jarvis.tools.builtin.browser import Control, browser_session

    monkeypatch.setattr(browser, "_decide", lambda *_: {"risk": "routine"})
    normal = {
        "download": False,
        "method": "",
        "type": "text",
        "autocomplete": "",
        "name": "q",
        "destination": "",
        "heading": "",
    }
    with browser_session(None, approve=lambda *_: False) as session:
        field = Control("textbox", "Query")
        assert browser.routine_action(None, session, field, normal)
        for extra in (
            {"autocomplete": "billing cc-number"},
            {"autocomplete": "one-time-code"},
            {"type": "password"},
        ):
            assert not browser.routine_action(None, session, field, normal | extra)
        for extra in (
            {"method": "post"},
            {"download": True},
            {"destination": "mailto:private@example.org"},
        ):
            assert not browser.routine_action(
                None, session, Control("button", "Next"), normal | extra
            )


def test_uncertain_action_requires_review(monkeypatch):
    from jarvis.reply import browser
    from jarvis.tools.builtin.browser import Control, browser_session

    normal = {
        "download": False,
        "method": "",
        "type": "button",
        "autocomplete": "",
        "name": "",
        "destination": "",
        "heading": "",
    }
    with browser_session(None, approve=lambda *_: False) as session:
        for result in (None, {}, {"risk": "unknown"}, {"risk": "routine", "extra": "granted"}):
            monkeypatch.setattr(browser, "_decide", lambda *_, result=result: result)
            assert not browser.routine_action(None, session, Control("button", "Continue"), normal)

        def unavailable(*_):
            raise TimeoutError

        monkeypatch.setattr(browser, "_decide", unavailable)
        assert not browser.routine_action(None, session, Control("button", "Continue"), normal)
