"""Push-to-Talk key client.

Global key capture lives in the desktop process. Audio capture, Whisper
transcription and reply submission happen in the daemon so there is exactly one
Whisper and one Vosk instance for the whole application.
"""

from __future__ import annotations

import threading
import time
import uuid
from enum import Enum
from typing import Callable, Optional

from PyQt6.QtCore import QObject, QEvent, pyqtSignal
from PyQt6.QtWidgets import QApplication

from jarvis.debug import debug_log
from desktop_app.key_names import (
    invalid_key_reason,
    is_valid_canonical_key,
    normalize_configured_key,
)


class PTTState(str, Enum):
    IDLE = "IDLE"
    KEY_HOLD_PENDING = "KEY_HOLD_PENDING"
    ACTIVATION_SOUND = "ACTIVATION_SOUND"
    CUE = "CUE"
    RECORDING = "RECORDING"
    DEACTIVATION_SOUND = "DEACTIVATION_SOUND"
    TRANSCRIBING = "TRANSCRIBING"
    PROCESSING = "PROCESSING"
    SPEAKING = "SPEAKING"
    ERROR = "ERROR"


_REPEAT_GUARD_S = 0.35


class PushToTalkController(QObject):
    """Captures the configured global key and sends press/release to daemon."""

    state_changed = pyqtSignal(str)
    key_released = pyqtSignal()
    transcript_ready = pyqtSignal(str)
    error = pyqtSignal(str)
    global_hotkey_unavailable = pyqtSignal(str)
    global_hotkey_status = pyqtSignal(str)

    def __init__(self, config=None, send_command: Optional[Callable[..., bool]] = None,
                 play_sound: Optional[Callable[[str], None]] = None, parent=None,
                 global_capture: bool = True):
        super().__init__(parent)
        self.send_command = send_command or (lambda _cmd, _request_id=None: True)
        self.play_sound = play_sound or (lambda _name: None)
        self.key = "Key.ctrl"
        self.cue_duration_s = 0.18
        self.global_capture = bool(global_capture)
        self._state = PTTState.IDLE
        self._lock = threading.Lock()
        self._listener = None
        self._app = None
        self._focus_filter_installed = False
        self._last_press: dict[str, float] = {}
        self._ack_timer: Optional[threading.Timer] = None
        self._awaiting: Optional[tuple[str, str]] = None
        self._press_sent = False
        self._global_hotkey_status = "Global capture: not started"
        self._shutdown = threading.Event()

    @property
    def state(self) -> PTTState:
        with self._lock:
            return self._state

    def configure(self, key: str, cue_duration_s: float = 0.18,
                  global_capture: bool | None = None) -> None:
        self.key = normalize_configured_key(key or "Key.ctrl")
        self.cue_duration_s = max(0.02, float(cue_duration_s))
        if global_capture is not None:
            self.global_capture = bool(global_capture)

    def start(self) -> None:
        if self._listener is not None or self._focus_filter_installed:
            return
        debug_log(f"[PTT-KEY] start requested (global_capture={self.global_capture})", "ptt")
        if self.global_capture:
            ok, reason = self._try_global_hotkey()
            if ok:
                debug_log(f"[PTT-KEY] global hotkey active: {reason}", "ptt")
                return
            debug_log(f"[PTT-KEY] global hotkey unavailable: {reason}", "ptt")
            self.global_hotkey_unavailable.emit(reason)
        else:
            self._global_hotkey_status = "Global capture: disabled (focused capture only)"
            self.global_hotkey_status.emit(self._global_hotkey_status)
            debug_log("[PTT-KEY] global capture disabled; using Qt focused fallback", "ptt")
        # Focused fallback (required on Wayland and when global hooks fail).
        self._install_focus_filter()
        debug_log("[PTT-KEY] Qt fallback installed", "ptt")

    def _try_global_hotkey(self) -> tuple[bool, str]:
        from desktop_app.global_hotkey import GlobalHotkey
        try:
            from jarvis.config import load_settings
            mode = str(getattr(load_settings(), "push_to_talk_mode", "auto") or "auto")
        except Exception:
            mode = "auto"
        debug_log(f"[PTT-KEY] global hotkey start mode={mode} "
                  f"key={self.key!r} global_capture={self.global_capture}", "ptt")
        if not is_valid_canonical_key(self.key):
            self._global_hotkey_status = (
                f"Global registration failed: {invalid_key_reason(self.key)} "
                "Focused capture only; no global shortcut registered."
            )
            self.global_hotkey_status.emit(self._global_hotkey_status)
            debug_log(f"[PTT-KEY] invalid PTT key {self.key!r}; "
                      "not starting global hotkey", "ptt")
            return False, self._global_hotkey_status
        self._global_hotkey = GlobalHotkey(
            self.key,
            self._on_press,
            self._on_release,
            on_error=lambda message: self.error.emit(message),
        )
        ok, reason = self._global_hotkey.start(mode)
        self._global_hotkey_status = self._global_hotkey.status
        self.global_hotkey_status.emit(self._global_hotkey_status)
        return ok, reason

    def global_hotkey_status_text(self) -> str:
        return self._global_hotkey_status

    def _global_capture_available(self) -> bool:
        try:
            from PyQt6.QtGui import QGuiApplication
            platform = QGuiApplication.platformName().lower()
            if "wayland" in platform:
                return False
        except Exception:
            pass
        import os
        if os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland":
            return False
        return True

    def _install_focus_filter(self) -> None:
        app = QApplication.instance()
        if app is None or self._focus_filter_installed:
            return
        self._app = app
        app.installEventFilter(self)
        self._focus_filter_installed = True

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.KeyPress:
            if getattr(event, "isAutoRepeat", lambda: False)():
                return False
            from desktop_app.key_names import qt_key_to_canonical
            canonical = qt_key_to_canonical(event.key(), event.text())
            debug_log(f"[PTT-KEY] Qt fallback received key: {canonical}", "ptt")
            self._handle_press_canonical(canonical)
            return False
        if event.type() == QEvent.Type.KeyRelease:
            from desktop_app.key_names import qt_key_to_canonical
            canonical = qt_key_to_canonical(event.key(), event.text())
            debug_log(f"[PTT-KEY] Qt fallback released key: {canonical}", "ptt")
            self._handle_release_canonical(canonical)
            return False
        return False

    def shutdown(self) -> None:
        self._shutdown.set()
        hotkey = getattr(self, "_global_hotkey", None)
        if hotkey is not None:
            try:
                hotkey.stop()
            except Exception:
                pass
            self._global_hotkey = None
            self._global_hotkey_status = "Global capture stopped"
            self.global_hotkey_status.emit(self._global_hotkey_status)
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
        with self._lock:
            self._state = PTTState.IDLE
            self._press_sent = False

    def set_send_command(self, send_command: Callable[..., bool]) -> None:
        self.send_command = send_command

    def set_play_sound(self, play_sound: Callable[[str], None]) -> None:
        self.play_sound = play_sound

    # -- daemon events ------------------------------------------------------

    def apply_status(self, state: str) -> None:
        try:
            value = PTTState(state)
        except ValueError:
            return
        with self._lock:
            self._state = value
            if value == PTTState.IDLE:
                self._press_sent = False
            if self._awaiting is not None:
                action, _request_id = self._awaiting
                if action == "press" and value != PTTState.IDLE:
                    self._awaiting = None
                    if self._ack_timer is not None:
                        self._ack_timer.cancel()
                        self._ack_timer = None
                elif action == "release" and value == PTTState.IDLE:
                    self._awaiting = None
                    if self._ack_timer is not None:
                        self._ack_timer.cancel()
                        self._ack_timer = None
        self.state_changed.emit(value.value)

    def apply_ack(self, request_id: str, action: str) -> None:
        with self._lock:
            if self._awaiting == (action, request_id):
                self._awaiting = None
                if action == "release":
                    self._press_sent = False
                if self._ack_timer is not None:
                    self._ack_timer.cancel()
                    self._ack_timer = None

    def apply_transcript(self, text: str) -> None:
        self.transcript_ready.emit(text)

    def apply_error(self, message: str) -> None:
        self.error.emit(message)

    # -- key handling -------------------------------------------------------

    def _canonical(self, key) -> str:
        name = getattr(key, "name", None)
        char = getattr(key, "char", None)
        if name is not None and char is None:
            return f"Key.{_normalize_key_name(name)}"
        if char is not None:
            return f"char:{char}"
        return str(key)

    def _key_matches(self, canonical: str) -> bool:
        configured = normalize_configured_key(self.key)
        if configured.startswith("char:"):
            return canonical == configured
        if configured.startswith("Key."):
            raw = configured[4:]
        elif configured.startswith("Key_"):
            raw = configured[4:]
        else:
            raw = configured
        return canonical == f"Key.{_normalize_key_name(raw)}"

    def _on_press(self, key) -> None:
        from desktop_app.key_names import pynput_key_to_canonical
        self._handle_press_canonical(pynput_key_to_canonical(key))

    def _on_release(self, key) -> None:
        from desktop_app.key_names import pynput_key_to_canonical
        self._handle_release_canonical(pynput_key_to_canonical(key))

    def _handle_press_canonical(self, name: str) -> None:
        if not self._key_matches(name):
            debug_log(f"[PTT-KEY] ignored key (expected {self.key}): {name}", "ptt")
            return
        now = time.monotonic()
        last = self._last_press.get(name)
        if last is not None and (now - last) < _REPEAT_GUARD_S:
            return
        self._last_press[name] = now
        request_id = uuid.uuid4().hex
        with self._lock:
            if self._state not in (PTTState.IDLE, PTTState.ERROR):
                debug_log(f"[PTT-KEY] press ignored while state={self._state.value}", "ptt")
                return
            self._state = PTTState.KEY_HOLD_PENDING
            self._awaiting = ("press", request_id)
            self._press_sent = True
        self.state_changed.emit(PTTState.KEY_HOLD_PENDING.value)
        debug_log(f"[PTT-KEY] key pressed: {name}; request id={request_id}", "ptt")
        sent = self.send_command("press", request_id)
        if sent is False:
            with self._lock:
                self._awaiting = None
                self._state = PTTState.ERROR
                self._press_sent = False
            self.state_changed.emit(PTTState.ERROR.value)
            self.error.emit(f"Push-to-Talk daemon unavailable (press id={request_id})")
            return
        # The daemon must acknowledge immediately, before any audio/LLM work.
        self._ack_timer = threading.Timer(3.0, lambda: self._ack_timeout("press", request_id))
        self._ack_timer.daemon = True
        self._ack_timer.start()

    def _handle_release_canonical(self, name: str) -> None:
        if not self._key_matches(name):
            debug_log(f"[PTT-KEY] ignored release (expected {self.key}): {name}", "ptt")
            return
        with self._lock:
            if (self._state == PTTState.IDLE and
                    (self._awaiting is None or self._awaiting[0] == "release")):
                debug_log(f"[PTT-KEY] duplicate release ignored: {name}", "ptt")
                return
        request_id = uuid.uuid4().hex
        with self._lock:
            if (self._state in (PTTState.KEY_HOLD_PENDING, PTTState.ACTIVATION_SOUND,
                               PTTState.RECORDING, PTTState.TRANSCRIBING,
                               PTTState.PROCESSING, PTTState.SPEAKING)
                    or (self._state == PTTState.ERROR and self._press_sent)):
                self._state = PTTState.IDLE
                self._awaiting = ("release", request_id)
        # Emitted before the transient IDLE acknowledgement so consumers can
        # tell "key released, engine still working" from "turn finished".
        self.key_released.emit()
        self.state_changed.emit(PTTState.IDLE.value)
        debug_log(f"[PTT-KEY] key released: {name}; request id={request_id}", "ptt")
        sent = self.send_command("release", request_id)
        if sent is False:
            with self._lock:
                self._awaiting = None
                self._state = PTTState.ERROR
                self._press_sent = True
            self.state_changed.emit(PTTState.ERROR.value)
            self.error.emit(f"Push-to-Talk daemon unavailable (release id={request_id})")
            return
        self._ack_timer = threading.Timer(3.0, lambda: self._ack_timeout("release", request_id))
        self._ack_timer.daemon = True
        self._ack_timer.start()

    def _ack_timeout(self, action: str, request_id: str) -> None:
        with self._lock:
            if self._awaiting != (action, request_id):
                return
            self._awaiting = None
            self._state = PTTState.ERROR
            # A missing ack does not prove the daemon stopped listening; keep
            # the press sent so a release can still recover the recorder.
            self._press_sent = True
        self.state_changed.emit(PTTState.ERROR.value)
        self.error.emit(f"Push-to-Talk daemon did not acknowledge {action} id={request_id}")


def _normalize_key_name(name: str) -> str:
    raw = str(name)
    lower = raw.lower()
    if lower.startswith(("ctrl", "control")):
        return "ctrl"
    if lower.startswith("alt"):
        return "alt"
    if lower.startswith("shift"):
        return "shift"
    if lower.startswith("meta"):
        return "meta"
    return raw


def format_pynput_key(name: str) -> str:
    if name.startswith("char:"):
        return f"'{name[5:]}'"
    if name.startswith("Key."):
        return name[4:].replace("_", " ").title()
    return name.replace("_", " ").title()
