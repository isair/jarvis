#!/usr/bin/env python3
"""Host integration check for the KGlobalAccel helper client.

Starts the real helper through the Python client, verifies the ready line,
performs a synthetic D-Bus shortcut activation (not a physical key press) to
exercise the press JSON path, then stops the helper and checks cleanup.
"""
import os
import subprocess
import sys
import threading
import time

import importlib.util

_client_path = "/home/zubair/Projects/jarvis-pico/src/desktop_app/kglobalaccel_helper_client.py"
_spec = importlib.util.spec_from_file_location("kglobalaccel_helper_client", _client_path)
_client_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_client_mod)
KGlobalAccelHelperClient = _client_mod.KGlobalAccelHelperClient

HELPER = os.environ.get(
    "JARVIS_KGLOBALACCEL_HELPER",
    "/home/zubair/Projects/jarvis-pico/tools/kglobalaccel_helper/build/jarvis_kglobalaccel_helper",
)
DBUS = ["qdbus6", "--literal", "org.kde.kglobalaccel", "/kglobalaccel",
        "org.kde.KGlobalAccel.allComponents"]


def dbus(*args):
    return subprocess.run(args, capture_output=True, text=True)


def main():
    events = []
    disconnected = []
    press = threading.Event()
    release = threading.Event()
    disc = threading.Event()

    client = KGlobalAccelHelperClient(
        HELPER,
        on_press=lambda: (events.append("press"), press.set()),
        on_release=lambda: (events.append("release"), release.set()),
        on_disconnect=lambda message: (disconnected.append(message), disc.set()),
        ready_timeout=5,
    )
    ok, reason = client.start(key="F9")
    print("START_OK", ok)
    print("START_REASON", reason)
    print("DETAILS", client.details)
    if not ok:
        return 1

    comps = dbus(*DBUS).stdout
    print("HAS_COMPONENT", "jarvis" in comps.lower())
    print("SHORTCUT_NAMES", dbus(
        "qdbus6", "--literal", "org.kde.kglobalaccel",
        "/component/jarvis_kglobalaccel_helper",
        "org.kde.kglobalaccel.Component.shortcutNames",
    ).stdout.strip())

    # Synthetic activation of the registered action (not a physical key press).
    subprocess.run([
        "qdbus6", "--literal", "org.kde.kglobalaccel",
        "/component/jarvis_kglobalaccel_helper",
        "org.kde.kglobalaccel.Component.invokeShortcut", "jarvis_ptt",
    ], check=False, capture_output=True, text=True)
    got_press = press.wait(3)
    print("SYNTHETIC_PRESS_RECEIVED", got_press)
    print("EVENTS_SO_FAR", events)

    client.stop()
    deadline = time.time() + 3
    while time.time() < deadline and not disc.is_set():
        time.sleep(0.05)
    print("DISCONNECT_EVENT", bool(disconnected), disconnected[:1])
    time.sleep(1)
    comps_after = dbus(*DBUS).stdout
    print("COMPONENT_AFTER_STOP", "jarvis" in comps_after.lower())
    return 0 if ok and got_press else 1


if __name__ == "__main__":
    raise SystemExit(main())
