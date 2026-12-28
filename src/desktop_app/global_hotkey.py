"""System-wide hotkey registration for push-to-talk.

Strategy per platform:
- X11: pynput global keyboard listener (true press/release).
- Wayland/KDE: no supported API exposes raw global key press/release; the
  caller is told explicitly and falls back to focused capture. A toggle is
  intentionally NOT used as a substitute for hold-to-talk.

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
        """Wayland cannot provide raw global key up/down to a client.

        XDG Desktop Portal GlobalShortcuts and KDE KGlobalAccel expose a
        single activation (press) action, not a separate key-up event. There
        is no supported Wayland API for holding a key globally and receiving
        its release. Jarvis therefore does not register a toggle or fake
        release: it reports the limitation and the caller uses focused capture.
        """
        try:
            from PyQt6.QtDBus import QDBusConnection
            bus = QDBusConnection.sessionBus()
            if not bus.isConnected():
                return False, ("Wayland session D-Bus not connected. Global key "
                              "hold/release is not exposed to clients on Wayland; "
                              "focused capture fallback is used.")
            # No supported global key-up API exists. Report explicitly.
            return False, ("Wayland does not expose global key press/release to "
                          "ordinary clients. XDG portal GlobalShortcuts and KDE "
                          "KGlobalAccel only provide activation, not key-up. "
                          "True hold-to-talk would require a KDE-native component "
                          "or compositor protocol; not available in this build. "
                          "Focused capture fallback is used.")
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
