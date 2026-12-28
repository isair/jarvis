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
        """Try XDG Desktop Portal GlobalShortcuts on Wayland.

        The portal only exposes activation (press) events; it does not provide
        raw key-up events. Jarvis therefore uses activation as a global toggle
        (first activation starts, second stops) when the portal is available.
        This is still global and focus independent, but not raw hold/release.
        """
        try:
            from PyQt6.QtDBus import QDBusConnection, QDBusMessage, QDBusArgument
            bus = QDBusConnection.sessionBus()
            if not bus.isConnected():
                return False, "session D-Bus not connected"
            if not bus.serviceExists("org.freedesktop.portal.Desktop"):
                return False, "xdg-desktop-portal service not running"
            iface = "org.freedesktop.portal.GlobalShortcuts"
            path = "/org/freedesktop/portal/desktop"

            def _dict_args(pairs):
                arg = QDBusArgument()
                arg.beginDictionary()
                for k, v in pairs:
                    arg.append(k, v)
                arg.endDictionary()
                return arg

            def _call(method: str, args):
                msg = QDBusMessage.createMethodCall(
                    "org.freedesktop.portal.Desktop", path, iface, method)
                for a in args:
                    msg.appendArgument(a)
                return bus.call(msg)

            token = f"jarvis{os.getpid()}"
            req = _call("CreateSession", [_dict_args([
                ("handle_token", token),
                ("session_handle_token", token + "_s"),
            ])])
            if req.type() != QDBusMessage.MessageType.Reply:
                return False, f"CreateSession failed: {req.errorMessage()}"
            sess = req.arguments()[0]
            shortcuts = [{
                "id": "jarvis-ptt",
                "description": "Jarvis push-to-talk",
                "default_trigger": "Ctrl",
                "preferred_trigger": "Ctrl",
                "default_states": ["active"],
            }]
            reg = _call("Register", [
                QDBusArgument().beginStructure().append(sess).endStructure(),
                _dict_args([("shortcuts", shortcuts)]),
            ])
            if reg.type() != QDBusMessage.MessageType.Reply:
                return False, f"Register failed: {reg.errorMessage()}"
            bus.connect(
                "org.freedesktop.portal.Desktop", path, iface, "HandleActivation",
                self._on_activate,
            )
            self._portal_session = sess
            self._activated = False
            self._active = True
            return True, ("XDG portal GlobalShortcuts registered (activation toggle; "
                         "Wayland does not expose raw key-up)")
        except Exception as exc:
            return False, f"Wayland global hotkey unavailable: {exc}"

    def _on_activate(self, handle, shortcut_id, keys):
        """Portal activation: toggle PTT press/release (activation only)."""
        try:
            if getattr(self, "_activated", False):
                self._activated = False
                self._on_release(self.key)
            else:
                self._activated = True
                self._on_press(self.key)
        except Exception as exc:
            debug_log(f"[PTT-KEY] portal activation failed: {exc}", "ptt")

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
        self._active = False
