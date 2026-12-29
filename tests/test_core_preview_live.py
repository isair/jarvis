"""Tests for the 1-second live preview of selected energy cores."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtCore import QTimer

from desktop_app.voice_hud_controller import VoiceHUDController
from jarvis.core_themes import CORE_THEMES


class _FakeOverlay:
    def __init__(self):
        self.states = []
        self.configure_calls = []
        self.shutdown_count = 0

    def configure(self, screen=None, theme=None, size_percent=None, output_metadata=None):
        self.configure_calls.append((screen, theme, size_percent))
        return True

    def set_state(self, state):
        self.states.append(str(state).upper())
        return True

    def shutdown(self):
        self.shutdown_count += 1


@pytest.fixture
def controller(qapp):
    overlay = _FakeOverlay()
    ctl = VoiceHUDController(overlay=overlay, enabled=True, watchdog_ms=300)
    yield ctl
    ctl.shutdown()


def test_preview_starts_on_core_selection(controller, monkeypatch):
    # Avoid real timers firing during the test.
    monkeypatch.setattr(QTimer, "start", lambda self, *a, **k: None)
    assert controller.preview_core("plasma_violet") is True
    assert controller._preview_active is True
    assert "PREVIEW" in controller._overlay.states
    assert controller._overlay.configure_calls[-1][1] == "plasma_violet"


def test_preview_ends_after_1000_ms(controller, monkeypatch):
    calls = []
    monkeypatch.setattr(QTimer, "start", lambda self, *a, **k: calls.append((self, a, k)))
    controller.preview_core("classic_amber")
    # Simulate the single-shot timeout.
    controller._finish_preview()
    assert controller._preview_active is False
    assert controller.state == "HIDDEN"


def test_fast_switch_restarts_timer(controller, monkeypatch):
    monkeypatch.setattr(QTimer, "start", lambda self, *a, **k: None)
    controller.preview_core("classic_amber")
    first_token = controller._preview_token
    controller.preview_core("arc_reactor")
    assert controller._preview_token > first_token
    assert controller._overlay.configure_calls[-1][1] == "arc_reactor"
    assert controller._preview_core == "arc_reactor"


def test_all_ten_themes_supported(controller, monkeypatch):
    monkeypatch.setattr(QTimer, "start", lambda self, *a, **k: None)
    for name in CORE_THEMES:
        controller._cancel_preview()
        assert controller.preview_core(name) is True
        assert controller._overlay.configure_calls[-1][1] == name


def test_f9_has_precedence_during_preview(controller, monkeypatch):
    monkeypatch.setattr(QTimer, "start", lambda self, *a, **k: None)
    controller.preview_core("classic_amber")
    controller.handle_ptt_state("RECORDING")
    assert controller._preview_active is False
    assert controller.state == "LISTENING"
    # A late timeout must not hide the active voice HUD.
    controller._finish_preview()
    assert controller.state == "LISTENING"


def test_preview_does_not_change_saved_settings(controller, monkeypatch, tmp_path):
    monkeypatch.setattr(QTimer, "start", lambda self, *a, **k: None)
    import jarvis.config as cfg
    path = tmp_path / "config.json"
    path.write_text('{"ui_core_theme": "classic_amber"}', encoding="utf-8")
    monkeypatch.setattr(cfg, "get_config_path", lambda: path)
    controller.preview_core("plasma_violet")
    import json
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["ui_core_theme"] == "classic_amber"
