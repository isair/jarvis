"""Unit tests for the Push-to-Talk state machine and core previews."""

import json
import os
import time

import pytest

from desktop_app.ai_core_widget import CORE_THEMES, CORE_THEME_CHOICES
from desktop_app.core_previews import PREVIEW_DIR, preview_path
from desktop_app.push_to_talk import PTTConfig, PTTState, PushToTalkController, format_pynput_key


class FakeKey:
    def __init__(self, name="ctrl_r"):
        self.name = name
        self.char = None


class FakeCharKey:
    def __init__(self, char="a"):
        self.char = char
        self.name = None


def test_ten_core_themes_are_distinct_and_previews_exist():
    assert len(CORE_THEMES) == 10
    assert len(CORE_THEME_CHOICES) == 10
    for name in CORE_THEMES:
        assert os.path.exists(preview_path(name)), f"missing preview for {name}"


def test_format_pynput_key():
    assert format_pynput_key("Key.ctrl_r") == "Ctrl R"
    assert format_pynput_key("char: ") == "' '"


def test_release_during_cue_cancels_recording(qapp):
    controller = PushToTalkController(config=PTTConfig(key="Key.ctrl_r", cue_duration_s=0.05))
    states = []
    controller.state_changed.connect(states.append)
    controller._on_press(FakeKey("ctrl_r"))
    assert controller.state == PTTState.CUE
    controller._on_release(FakeKey("ctrl_r"))
    # Give the short cue timer a chance to observe the release.
    deadline = time.monotonic() + 1.0
    while controller.state != PTTState.IDLE and time.monotonic() < deadline:
        time.sleep(0.01)
    assert controller.state == PTTState.IDLE
    assert "CUE" in states
    assert "RECORDING" not in states


def test_press_then_release_starts_recording_and_transcription(qapp, monkeypatch):
    controller = PushToTalkController(
        config=PTTConfig(key="Key.ctrl_r", cue_duration_s=0.01),
        submit_text=lambda text: None,
    )
    started = {}
    stopped = {}

    def fake_begin():
        started["called"] = True
        controller._set_state(PTTState.RECORDING)

    def fake_stop_transcribe():
        stopped["called"] = True
        controller._set_state(PTTState.IDLE)

    monkeypatch.setattr(controller, "_begin_recording", fake_begin)
    monkeypatch.setattr(controller, "_stop_and_transcribe", fake_stop_transcribe)

    controller._on_press(FakeKey("ctrl_r"))
    assert controller.state == PTTState.CUE
    # Release after the cue has fired.
    deadline = time.monotonic() + 1.0
    while controller.state == PTTState.CUE and time.monotonic() < deadline:
        time.sleep(0.01)
    assert started.get("called") is True
    controller._on_release(FakeKey("ctrl_r"))
    assert stopped.get("called") is True
    assert controller.state == PTTState.IDLE


def test_transcription_submits_text_and_returns_to_idle(qapp):
    received = []
    controller = PushToTalkController(
        config=PTTConfig(),
        submit_text=received.append,
    )
    controller._transcribe = lambda audio: "hello jarvis"
    controller._transcribe_and_submit("audio")
    deadline = time.monotonic() + 2.0
    while controller.state != PTTState.IDLE and time.monotonic() < deadline:
        time.sleep(0.01)
    assert received == ["hello jarvis"]
    assert controller.state == PTTState.IDLE


def test_empty_transcription_does_not_submit(qapp):
    received = []
    controller = PushToTalkController(
        config=PTTConfig(),
        submit_text=received.append,
    )
    controller._transcribe = lambda audio: "   "
    controller._transcribe_and_submit("audio")
    deadline = time.monotonic() + 2.0
    while controller.state != PTTState.IDLE and time.monotonic() < deadline:
        time.sleep(0.01)
    assert received == []
    assert controller.state == PTTState.IDLE


def test_whisper_error_becomes_error_state(qapp):
    controller = PushToTalkController(config=PTTConfig(), submit_text=lambda text: None)

    def boom(_audio):
        raise RuntimeError("model missing")

    controller._transcribe = boom
    errors = []
    controller.error.connect(errors.append)
    controller._transcribe_and_submit("audio")
    deadline = time.monotonic() + 2.0
    while controller.state != PTTState.ERROR and time.monotonic() < deadline:
        time.sleep(0.01)
    assert controller.state == PTTState.ERROR
    assert errors and "model missing" in errors[0]


def test_settings_voice_mode_and_key_persist(settings_config_path, qapp):
    import json
    from desktop_app.settings_window import SettingsWindow

    window = SettingsWindow()
    window._voice_widgets["mode"].setCurrentIndex(1)  # Push-to-Talk
    window._voice_widgets["key_label"].setText("Ctrl R")
    # Simulate a captured key through the private merged value used by the page.
    window._merged["push_to_talk_key"] = "Key.ctrl_r"
    window._on_save()

    saved = json.loads(settings_config_path.read_text(encoding="utf-8"))
    assert saved["voice_control_mode"] == "push_to_talk"
    assert saved["push_to_talk_key"] == "Key.ctrl_r"


def test_settings_default_voice_values_are_omitted(settings_config_path, qapp):
    import json
    from desktop_app.settings_window import SettingsWindow

    window = SettingsWindow()
    window._on_save()
    saved = json.loads(settings_config_path.read_text(encoding="utf-8"))
    assert "voice_control_mode" not in saved
    assert "push_to_talk_key" not in saved


def test_config_core_theme_aliases_and_default(tmp_path, monkeypatch):
    from jarvis.config import load_settings, get_default_config
    defaults = get_default_config()
    for key in ("ui_core_theme", "core_theme", "ai_core_theme", "core_style",
                "energy_core", "reactor_theme", "ai_core_style", "ui_core",
                "ui_core_style", "ui_energy_core", "core", "style"):
        assert defaults[key] == "classic_amber"

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"ui_core_theme": "neon_magenta"}), encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(cfg_path))
    cfg = load_settings()
    assert cfg.ui_core_theme == "neon_magenta"
    assert cfg.core_theme == "neon_magenta"
    assert cfg.ai_core_theme == "neon_magenta"


def test_config_voice_mode_defaults(tmp_path, monkeypatch):
    from jarvis.config import load_settings
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(cfg_path))
    cfg = load_settings()
    assert cfg.voice_control_mode == "wake_word"
    assert cfg.push_to_talk_key == "Key_Control"
    assert cfg.push_to_talk_enabled is False


def test_qt_key_fallback_mapping():
    from PyQt6.QtCore import Qt
    from desktop_app.push_to_talk import PushToTalkController
    assert PushToTalkController._qt_key_to_canonical(Qt.Key.Key_Space) == "char: "
    assert PushToTalkController._qt_key_to_canonical(Qt.Key.Key_Control) == "Key.ctrl"
    assert PushToTalkController._qt_key_to_canonical(Qt.Key.Key_A) == "char:a"


def test_key_normalization_accepts_ctrl_variants():
    from desktop_app.push_to_talk import PushToTalkController
    controller = PushToTalkController(config=PTTConfig(key="Key_Control"))
    assert controller._key_matches_config("Key.ctrl")
    assert not controller._key_matches_config("Key.space")
