import json
import os
import stat
import sys
import time
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from desktop_app import global_hotkey
from desktop_app.key_names import is_valid_canonical_key
from jarvis.config import load_settings


def _write_script(path, body):
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _fake_helper(path):
    _write_script(path, """#!/bin/sh
printf '{"event":"ready","shortcut":"F9","component":"test","action":"ptt"}\\n'
sleep 30
""")


def test_helper_key_conversion():
    assert global_hotkey._helper_key("Key.f9") == "F9"
    assert global_hotkey._helper_key("char: ") == "Space"
    assert global_hotkey._helper_key("char:a") == "a"
    assert global_hotkey._helper_key("Key.page_down") == "PageDown"
    assert global_hotkey._helper_key("Key.ctrl") == "Ctrl"
    assert global_hotkey._portal_trigger("Key.f9") == "F9"


def test_invalid_canonical_keys_are_rejected():
    assert is_valid_canonical_key("Key.f9")
    assert is_valid_canonical_key("Key.f24")
    assert is_valid_canonical_key("Key.ctrl")
    assert is_valid_canonical_key("char:a")
    assert is_valid_canonical_key("char: ")
    assert not is_valid_canonical_key("Key.16781571")
    assert not is_valid_canonical_key("Key.bad")
    assert not is_valid_canonical_key("Key.25")


def test_load_settings_reads_push_to_talk_mode(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "voice_control_mode": "push_to_talk",
        "push_to_talk_key": "Key.f9",
        "push_to_talk_mode": "hold",
        "push_to_talk_global_capture": True,
    }), encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(config_path))
    settings = load_settings()
    assert settings.push_to_talk_key == "Key.f9"
    assert settings.push_to_talk_mode == "hold"
    assert settings.push_to_talk_global_capture is True


def test_invalid_key_does_not_start_helper(tmp_path):
    helper = tmp_path / "fake_invalid_helper"
    _fake_helper(helper)
    hotkey = global_hotkey.GlobalHotkey(
        "Key.16781571",
        on_press=lambda key: None,
        on_release=lambda key: None,
    )
    with patch.dict(os.environ, {"JARVIS_KGLOBALACCEL_HELPER": str(helper)}), \
            patch("desktop_app.kglobalaccel_helper_client.KGlobalAccelHelperClient") as client_cls:
        ok, reason = hotkey.start("hold")
    assert not ok
    assert hotkey.mode is None
    assert "Invalid PTT key" in reason
    assert "No global shortcut registered" in reason
    client_cls.assert_not_called()


def test_wayland_hold_uses_helper(tmp_path):
    helper = tmp_path / "fake_helper"
    _fake_helper(helper)
    events = []
    hotkey = global_hotkey.GlobalHotkey(
        "Key.f9",
        on_press=lambda key: events.append(("press", key)),
        on_release=lambda key: events.append(("release", key)),
    )
    with patch.dict(os.environ, {"JARVIS_KGLOBALACCEL_HELPER": str(helper)}):
        ok, reason = hotkey.start("hold")
    assert ok, reason
    assert hotkey.mode == "hold"
    assert hotkey.active
    assert "hold-to-talk" in hotkey.status
    hotkey.stop()
    assert not hotkey.active


def test_wayland_auto_prefers_helper(tmp_path):
    helper = tmp_path / "fake_auto_helper"
    _fake_helper(helper)
    hotkey = global_hotkey.GlobalHotkey(
        "Key.f9",
        on_press=lambda key: None,
        on_release=lambda key: None,
    )
    with patch.dict(os.environ, {"JARVIS_KGLOBALACCEL_HELPER": str(helper)}):
        ok, reason = hotkey.start("auto")
    assert ok, reason
    assert hotkey.mode == "hold"
    assert "hold-to-talk" in hotkey.status
    hotkey.stop()


def test_wayland_toggle_toggles_on_press(tmp_path):
    helper = tmp_path / "fake_toggle_helper"
    _write_script(helper, """#!/bin/sh
printf '{"event":"ready","shortcut":"F9","component":"test","action":"ptt"}\n'
printf '{"event":"press"}\n'
sleep 0.2
printf '{"event":"press"}\n'
sleep 0.2
printf '{"event":"release"}\n'
sleep 0.2
printf '{"event":"press"}\n'
sleep 5
""")
    events = []
    hotkey = global_hotkey.GlobalHotkey(
        "Key.f9",
        on_press=lambda key: events.append(("press", key)),
        on_release=lambda key: events.append(("release", key)),
    )
    with patch.dict(os.environ, {"JARVIS_KGLOBALACCEL_HELPER": str(helper)}):
        ok, reason = hotkey.start("toggle")
    assert ok, reason
    assert hotkey.mode == "toggle"
    deadline = time.time() + 3
    while time.time() < deadline and len(events) < 3:
        time.sleep(0.02)
    hotkey.stop()
    # The first press starts, the second stops, the helper release is ignored,
    # and the third press starts again.
    assert events == [("press", "Key.f9"), ("release", "Key.f9"), ("press", "Key.f9")]


def test_wayland_hold_fails_without_toggle_fallback(tmp_path):
    hotkey = global_hotkey.GlobalHotkey(
        "Key.f9",
        on_press=lambda key: None,
        on_release=lambda key: None,
    )
    with patch.object(global_hotkey, "_find_helper", return_value=""):
        ok, reason = hotkey.start("hold")
    assert not ok
    assert hotkey.mode is None
    assert "hold mode has no toggle fallback" in reason
    assert "Focused capture only" in reason


def test_wayland_auto_without_helper_fails_explicitly(tmp_path):
    hotkey = global_hotkey.GlobalHotkey(
        "Key.f9",
        on_press=lambda key: None,
        on_release=lambda key: None,
    )
    with patch.object(global_hotkey, "_find_helper", return_value=""):
        ok, reason = hotkey.start("auto")
    # No portal in the isolated test environment; the important part is that
    # the result is explicit and does not claim a working global toggle.
    assert not ok
    assert "Wayland global hotkey unavailable" in reason or "registration failed" in reason
    assert hotkey.mode is None