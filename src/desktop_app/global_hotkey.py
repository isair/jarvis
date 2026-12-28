"""System-wide hotkey registration for push-to-talk.

Strategy per platform:
- X11: pynput global keyboard listener (true press/release for hold-to-talk;
  a press-only toggle is available when the user selects single-key toggle).
- Wayland/KDE: native KF6 KGlobalAccel helper first (true press/release,
  hold-to-talk), then the XDG Desktop Portal GlobalShortcuts activation for
  the single-key toggle fallback. A toggle is never presented as hold-to-talk.
  If hold mode is selected and no native helper is available, registration
  fails explicitly instead of silently substituting a toggle.

This module does not open a microphone and does not create a second capture
path; the daemon still owns audio.
"""

from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path
from typing import Callable, Optional

from desktop_app.key_names import invalid_key_reason, is_valid_canonical_key
from jarvis.debug import debug_log


def _find_helper() -> str:
    """Locate the built native KGlobalAccel helper."""
    env = os.environ.get("JARVIS_KGLOBALACCEL_HELPER")
    if env and os.path.isfile(env) and os.access(env, os.X_OK):
        return env
    which = shutil.which("jarvis_kglobalaccel_helper")
    if which:
        return which
    repo_root = Path(__file__).resolve().parents[2]
    candidates = (
        repo_root / "tools/kglobalaccel_helper/build/jarvis_kglobalaccel_helper",
        repo_root / "build/jarvis_kglobalaccel_helper",
        repo_root / "tools/kglobalaccel_helper/jarvis_kglobalaccel_helper",
    )
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return ""


def _helper_key(canonical: str) -> str:
    """Convert Jarvis's canonical key to a QKeySequence-compatible string."""
    text = str(canonical)
    if text.startswith("Key.f") and text[5:].isdigit():
        return "F" + text[5:]
    specials = {
        "Key.ctrl": "Ctrl",
        "Key.alt": "Alt",
        "Key.shift": "Shift",
        "Key.meta": "Meta",
        "Key.escape": "Esc",
        "Key.caps_lock": "CapsLock",
        "Key.num_lock": "NumLock",
        "Key.print": "Print",
        "Key.scroll_lock": "ScrollLock",
        "Key.pause": "Pause",
        "Key.insert": "Insert",
        "Key.home": "Home",
        "Key.end": "End",
        "Key.page_up": "PageUp",
        "Key.page_down": "PageDown",
        "Key.left": "Left",
        "Key.right": "Right",
        "Key.up": "Up",
        "Key.down": "Down",
    }
    if text in specials:
        return specials[text]
    if text.startswith("char:"):
        char = text[5:]
        return {
            " ": "Space",
            "\r": "Enter",
            "\n": "Enter",
            "\t": "Tab",
            "\b": "Backspace",
        }.get(char, char)
    return text.replace("Key.", "").replace("_", " ")


def _portal_trigger(canonical: str) -> str:
    """Convert Jarvis's canonical key to an XDG portal trigger string."""
    return _helper_key(canonical)


class GlobalHotkey:
    def __init__(self, key: str, on_press: Callable[[str], None],
                 on_release: Callable[[str], None],
                 on_error: Optional[Callable[[str], None]] = None):
        self.key = key
        self._on_press = on_press
        self._on_release = on_release
        self._on_error = on_error
        self._listener = None
        self._helper = None
        self._portal_session = None
        self._activated = False
        self._active = False
        self._mode: Optional[str] = None
        self._status = "Global capture: not started"
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._active

    @property
    def mode(self) -> Optional[str]:
        return self._mode

    @property
    def status(self) -> str:
        return self._status

    def start(self, mode: str = "auto") -> tuple[bool, str]:
        """Try to register globally. Returns (ok, reason)."""
        if self._active:
            return True, self._status
        mode = str(mode or "auto").lower()
        if mode not in ("auto", "hold", "toggle"):
            mode = "auto"
        if not is_valid_canonical_key(self.key):
            self._mode = None
            self._status = (f"Global registration failed: {invalid_key_reason(self.key)} "
                            "No global shortcut registered.")
            debug_log(f"[PTT-KEY] refusing invalid PTT key {self.key!r}", "ptt")
            return False, self._status
        try:
            from PyQt6.QtGui import QGuiApplication
            platform = QGuiApplication.platformName().lower()
        except Exception:
            platform = ""
        if "wayland" in platform or os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland":
            ok, reason = self._start_wayland(mode)
        else:
            ok, reason = self._start_x11(mode)
        if ok:
            self._active = True
        self._status = reason
        return ok, reason

    def _start_wayland(self, mode: str) -> tuple[bool, str]:
        helper_path = _find_helper()
        helper_reason = ""
        debug_log(f"[PTT-KEY] wayland mode={mode} key={self.key!r} "
                  f"helper={helper_path or 'none'}", "ptt")
        if helper_path and mode in ("hold", "toggle", "auto"):
            helper_key = _helper_key(self.key)
            debug_log(f"[PTT-KEY] helper key conversion {self.key!r} -> {helper_key!r}",
                      "ptt")
            try:
                from desktop_app.kglobalaccel_helper_client import KGlobalAccelHelperClient
                if mode == "toggle":
                    # The helper emits key-down/key-up; use key-down to toggle
                    # and ignore key-up so one key starts and stops recording.
                    toggle_state = {"active": False}

                    def _press(_event=None):
                        if toggle_state["active"]:
                            toggle_state["active"] = False
                            self._on_release(self.key)
                        else:
                            toggle_state["active"] = True
                            self._on_press(self.key)

                    def _release(_event=None):
                        # The next press toggles; key-up is not a stop.
                        return
                else:
                    def _press(_event=None):
                        self._on_press(self.key)

                    def _release(_event=None):
                        self._on_release(self.key)

                client = KGlobalAccelHelperClient(
                    helper_path,
                    _press,
                    _release,
                    on_disconnect=self._on_helper_disconnect,
                )
                ok, reason = client.start(key=helper_key)
                if ok:
                    self._helper = client
                    self._mode = "toggle" if mode == "toggle" else "hold"
                    debug_log(f"[PTT-KEY] helper active mode={self._mode} "
                              f"status={reason}", "ptt")
                    if mode == "toggle":
                        reason = ("native KGlobalAccel helper ready (global single-key "
                                  f"toggle; press again to stop); {reason}")
                    else:
                        reason = f"native KGlobalAccel helper ready (hold-to-talk); {reason}"
                    return True, reason
                helper_reason = reason
                debug_log(f"[PTT-KEY] native helper unavailable: {reason}", "ptt")
                if mode == "hold":
                    self._mode = None
                    return False, (f"Global registration failed: {reason}. "
                                  "Focused capture only; hold mode has no toggle fallback.")
            except Exception as exc:
                helper_reason = str(exc)
                debug_log(f"[PTT-KEY] native helper error: {exc}", "ptt")
                if mode == "hold":
                    self._mode = None
                    return False, (f"Global registration failed: {exc}. "
                                  "Focused capture only; hold mode has no toggle fallback.")
        else:
            debug_log("[PTT-KEY] native KGlobalAccel helper not found", "ptt")
            if mode == "hold":
                self._mode = None
                return False, ("Global registration failed: native KGlobalAccel helper "
                              "not built/available. Focused capture only; hold mode "
                              "has no toggle fallback.")

        # Auto/toggle fallback: the portal single-key toggle. Hold mode has
        # already returned above when no helper was available.
        ok, reason = self._start_portal()
        if ok and mode == "auto":
            reason = (f"{reason} (fallback: native helper unavailable: "
                      f"{helper_reason or 'unknown'})")
        return ok, reason

    def _start_x11(self, mode: str) -> tuple[bool, str]:
        try:
            from pynput import keyboard
            from desktop_app.key_names import pynput_key_to_canonical

            toggle = mode == "toggle"
            toggle_state = False

            def _press(_key):
                nonlocal toggle_state
                try:
                    canonical = pynput_key_to_canonical(_key)
                except Exception:
                    return
                if toggle:
                    if toggle_state:
                        toggle_state = False
                        self._on_release(self.key)
                    else:
                        toggle_state = True
                        self._on_press(self.key)
                else:
                    self._on_press(canonical)

            def _release(_key):
                if toggle:
                    # The next press toggles; a release is not a stop.
                    return
                try:
                    canonical = pynput_key_to_canonical(_key)
                except Exception:
                    return
                self._on_release(canonical)

            self._listener = keyboard.Listener(on_press=_press, on_release=_release)
            self._listener.start()
            self._mode = "toggle" if toggle else "hold"
            if toggle:
                return True, "pynput global listener (X11, single-key toggle)"
            return True, "pynput global listener (X11, hold-to-talk)"
        except Exception as exc:
            self._mode = None
            return False, f"global listener unavailable: {exc}"

    def _start_portal(self) -> tuple[bool, str]:
        try:
            from PyQt6.QtDBus import QDBusConnection, QDBusMessage, QDBusArgument
            bus = QDBusConnection.sessionBus()
            if not bus.isConnected():
                return False, "session D-Bus not connected"
            iface = "org.freedesktop.portal.GlobalShortcuts"
            path = "/org/freedesktop/portal/desktop"

            def _dict_args(pairs):
                arg = QDBusArgument()
                arg.beginMap()
                for key, value in pairs:
                    arg.append(key, value)
                arg.endMap()
                return arg

            def _shortcut_array(shortcuts):
                arg = QDBusArgument()
                arg.beginArray()
                for shortcut_id, options in shortcuts:
                    arg.beginTuple()
                    arg.append(shortcut_id)
                    arg.beginMap()
                    for key, value in options.items():
                        arg.append(key, value)
                    arg.endMap()
                    arg.endTuple()
                arg.endArray()
                return arg

            def _call(method: str, args):
                msg = QDBusMessage.createMethodCall(
                    "org.freedesktop.portal.Desktop", path, iface, method)
                for arg in args:
                    msg.appendArgument(arg)
                return bus.call(msg)

            token = f"jarvis{os.getpid()}"
            req = _call("CreateSession", [_dict_args([
                ("handle_token", token),
                ("session_handle_token", token + "_s"),
            ])])
            if req.type() != QDBusMessage.MessageType.Reply:
                return False, f"CreateSession failed: {req.errorMessage()}"
            session = req.arguments()[0]

            trigger = _portal_trigger(self.key)
            shortcuts = [(
                "jarvis-ptt",
                {
                    "description": "Jarvis push-to-talk (single-key toggle)",
                    "default_trigger": trigger,
                    "preferred_trigger": trigger,
                },
            )]
            parent_window = ""
            try:
                from PyQt6.QtWidgets import QApplication
                window = QApplication.primaryWindow()
                if window is not None:
                    parent_window = str(window.winId())
            except Exception:
                pass

            bound = _call("BindShortcuts", [
                session,
                _shortcut_array(shortcuts),
                parent_window,
                _dict_args([]),
            ])
            if bound.type() != QDBusMessage.MessageType.Reply:
                return False, f"BindShortcuts failed: {bound.errorMessage()}"
            session = bound.arguments()[0]

            bus.connect(
                "org.freedesktop.portal.Desktop", path, iface, "Activated",
                self._on_activate,
            )
            self._portal_session = session
            self._activated = False
            self._mode = "toggle"
            return True, ("XDG portal single-key toggle registered "
                          f"(trigger={trigger}); Wayland has no raw key-up "
                          "for hold-to-talk")
        except Exception as exc:
            self._mode = None
            return False, f"Wayland global hotkey unavailable: {exc}"

    def _on_activate(self, handle, shortcut_id, timestamp, options=None):
        """Portal Activated/Deactivated activation: single-key toggle."""
        try:
            if getattr(self, "_activated", False):
                self._activated = False
                self._on_release(self.key)
            else:
                self._activated = True
                self._on_press(self.key)
        except Exception as exc:
            debug_log(f"[PTT-KEY] portal activation failed: {exc}", "ptt")

    def _on_helper_disconnect(self, message: str) -> None:
        if not self._active:
            return
        self._active = False
        self._mode = None
        self._status = f"Global capture lost: {message}"
        try:
            self._on_release(self.key)
        except Exception:
            pass
        if self._on_error is not None:
            try:
                self._on_error(f"KGlobalAccel helper disconnected: {message}")
            except Exception:
                pass

    def stop(self) -> None:
        helper = getattr(self, "_helper", None)
        if helper is not None:
            try:
                helper.stop()
            except Exception:
                pass
            self._helper = None
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
        self._portal_session = None
        self._activated = False
        self._active = False
        self._mode = None
        self._status = "Global capture stopped"