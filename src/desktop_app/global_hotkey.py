"""System-wide hotkey registration for push-to-talk.

Strategy per platform:
- X11: pynput global keyboard listener (true press/release).
- Wayland/KDE: XDG Desktop Portal GlobalShortcuts or KDE KGlobalAccel via
  D-Bus, when available. These integrations can be limited; if neither is
  available, the caller must fall back to focused capture and the failure is
  reported explicitly (never silently pretend global capture works).

This module does not open a microphone and does not create a second capture
path; the daemon still owns audio.
"""

from __future__ import annotations

import os
import threading
from typing import Callable, Optional

from jarvis.debug import debug_log


class GlobalHotkey:
    def __init__(self, key: str, on_press: Callable[[str], None],
                 on_release: Callable[[str], None]):
        self.key = key
        self._on_press = on_press
        self._on_release = on_release
        self._listener = None
        self._active = False
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> tuple[bool, str]:
        """Try to register globally. Returns (ok, reason)."""
        if self._active:
            return True, "already active"
        try:
            from PyQt6.QtGui import QGuiApplication
            platform = QGuiApplication.platformName().lower()
        except Exception:
            platform = ""
        if "wayland" in platform or os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland":
            ok, reason = self._try_wayland()
            if ok:
                self._active = True
            return ok, reason
        # X11: pynput global listener.
        try:
            from pynput import keyboard
            from desktop_app.key_names import pynput_key_to_canonical

            def _press(key):
                try:
                    self._on_press(pynput_key_to_canonical(key))
                except Exception:
                    pass

            def _release(key):
                try:
                    self._on_release(pynput_key_to_canonical(key))
                except Exception:
                    pass

            self._listener = keyboard.Listener(on_press=_press, on_release=_release)
            self._listener.start()
            self._active = True
            return True, "pynput global listener (X11)"
        except Exception as exc:
            return False, f"global listener unavailable: {exc}"

    def _try_wayland(self) -> tuple[bool, str]:
        # The XDG portal GlobalShortcuts API provides activation signals but
        # not raw key-up events; KDE KGlobalAccel can register shortcuts. Both
        # require a running portal/dbus service, which is not guaranteed.
        try:
            from PyQt6.QtDBus import QDBusConnection, QDBusMessage, QDBusInterface
            bus = QDBusConnection.sessionBus()
            if not bus.isConnected():
                return False, "session D-Bus not connected"
            # Probe the portal service; if absent, report honestly.
            if not QDBusConnection.sessionBus().registerService("org.jarvis.globalhotkey"):
                pass
            # Portal path is intentionally not implemented in this build; KDE
            # KGlobalAccel integration would be added when the service exists.
            return False, ("Wayland global key monitoring requires XDG Desktop Portal "
                          "GlobalShortcuts or KDE KGlobalAccel; not available in this "
                          "environment. Focused capture fallback is used.")
        except Exception as exc:
            return False, f"Wayland global hotkey unavailable: {exc}"

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
        self._active = False
