#!/usr/bin/env python3
"""Host integration check for GlobalHotkey with the real KGlobalAccel helper."""
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, "/home/zubair/Projects/jarvis-pico/src")
from desktop_app.global_hotkey import GlobalHotkey

HELPER = "/home/zubair/Projects/jarvis-pico/tools/kglobalaccel_helper/build/jarvis_kglobalaccel_helper"
os.environ["JARVIS_KGLOBALACCEL_HELPER"] = HELPER
os.environ["XDG_SESSION_TYPE"] = "wayland"


def components():
    result = subprocess.run(
        ["qdbus6", "--literal", "org.kde.kglobalaccel", "/kglobalaccel",
         "org.kde.KGlobalAccel.allComponents"],
        capture_output=True, text=True,
    )
    return result.stdout


def has_jarvis_component():
    return "jarvis" in components().lower()


def main():
    events = []
    press = threading.Event()

    def on_press(key):
        events.append(("press", key))
        press.set()

    def on_release(key):
        events.append(("release", key))

    hotkey = GlobalHotkey("Key.f9", on_press, on_release)
    ok, reason = hotkey.start("hold")
    print("HOLD_START", ok, reason)
    print("HOLD_MODE", hotkey.mode)
    print("HOLD_STATUS", hotkey.status)
    print("COMPONENT_AFTER_START", has_jarvis_component())

    subprocess.run([
        "qdbus6", "--literal", "org.kde.kglobalaccel",
        "/component/jarvis_kglobalaccel_helper",
        "org.kde.kglobalaccel.Component.invokeShortcut", "jarvis_ptt",
    ], check=False, capture_output=True, text=True)
    got_press = press.wait(3)
    print("SYNTHETIC_PRESS_EVENT", got_press, events[-1:] if events else [])
    hotkey.stop()
    time.sleep(1)
    print("COMPONENT_AFTER_STOP", has_jarvis_component())
    print("ACTIVE_AFTER_STOP", hotkey.active)

    # Hold mode must not silently fall back to the portal toggle.
    hotkey2 = GlobalHotkey("Key.f9", on_press, on_release)
    import desktop_app.global_hotkey as gh
    original = gh._find_helper
    gh._find_helper = lambda: ""
    try:
        ok2, reason2 = hotkey2.start("hold")
    finally:
        gh._find_helper = original
    print("NO_HELPER_HOLD_OK", ok2)
    print("NO_HELPER_HOLD_REASON", reason2)
    print("NO_HELPER_HOLD_MODE", hotkey2.mode)

    # Auto mode should prefer the native helper when it is available.
    import desktop_app.global_hotkey as gh
    print("HELPER_DISCOVERY", gh._find_helper())
    hotkey3 = GlobalHotkey("Key.f9", on_press, on_release)
    ok3, reason3 = hotkey3.start("auto")
    print("AUTO_HELPER_START", ok3, reason3)
    print("AUTO_MODE", hotkey3.mode)
    hotkey3.stop()

    # Toggle mode with the real helper: the first synthetic key-down starts
    # recording. The second-press toggle logic is covered by the unit test.
    toggle_events = []
    toggle_press_event = threading.Event()

    def on_toggle_press(_key=None):
        toggle_events.append(("press", _key))
        toggle_press_event.set()

    def toggle_release(_key=None):
        toggle_events.append(("release", _key))

    hotkey4 = GlobalHotkey("Key.f9", on_toggle_press, toggle_release)
    ok4, reason4 = hotkey4.start("toggle")
    print("TOGGLE_START", ok4, reason4)
    print("TOGGLE_MODE", hotkey4.mode)
    print("TOGGLE_STATUS", hotkey4.status)
    if ok4:
        subprocess.run([
            "qdbus6", "--literal", "org.kde.kglobalaccel",
            "/component/jarvis_kglobalaccel_helper",
            "org.kde.kglobalaccel.Component.invokeShortcut", "jarvis_ptt",
        ], check=False, capture_output=True, text=True)
        got_toggle_press = toggle_press_event.wait(3)
        print("TOGGLE_SYNTHETIC_PRESS", got_toggle_press, toggle_events[-1:] if toggle_events else [])
        hotkey4.stop()
        time.sleep(1)
        print("TOGGLE_COMPONENT_AFTER_STOP", has_jarvis_component())
    else:
        got_toggle_press = False

    return 0 if ok and got_press and not ok2 and ok3 and ok4 and got_toggle_press else 1


if __name__ == "__main__":
    raise SystemExit(main())
