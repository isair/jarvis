"""Push-to-Talk key client.

Global key capture lives in the desktop process. Audio capture, Whisper
transcription and reply submission happen in the daemon so there is exactly one
Whisper and one Vosk instance for the whole application.
"""

from __future__ import annotations

import threading
import time
from enum import Enum
from typing import Callable, Optional

from PyQt6.QtCore import QObject, pyqtSignal


class PTTState(str, Enum):
    IDLE = "IDLE"
    CUE = "CUE"
    RECORDING = "RECORDING"
    TRANSCRIBING = "TRANSCRIBING"
    PROCESSING = "PROCESSING"
    SPEAKING = "SPEAKING"
    ERROR = "ERROR"


_REPEAT_GUARD_S = 0.35


class PushToTalkController(QObject):
    """Captures the configured global key and sends press/release to daemon."""

    state_changed = pyqtSignal(str)
    transcript_ready = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, config=None, send_command: Optional[Callable[[str], None]] = None,
                 play_sound: Optional[Callable[[str], None]] = None, parent=None):
        super().__init__(parent)
        self.send_command = send_command or (lambda _cmd: None)
        self.play_sound = play_sound or (lambda _name: None)
        self.key = "Key_Control"
        self.cue_duration_s = 0.18
        self._state = PTTState.IDLE
        self._lock = threading.Lock()
        self._listener = None
        self._last_press: dict[str, float] = {}
        self._release_timer: Optional[threading.Timer] = None
        self._shutdown = threading.Event()

    @property
    def state(self) -> PTTState:
        with self._lock:
            return self._state

    def configure(self, key: str, cue_duration_s: float = 0.18) -> None:
        self.key = key or "Key_Control"
        self.cue_duration_s = max(0.02, float(cue_duration_s))

    def start(self) -> None:
        if self._listener is not None:
            return
        try:
            from pynput import keyboard
        except Exception as exc:
            self.error.emit(f"Global key monitoring unavailable: {exc}")
            return
        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.start()

    def shutdown(self) -> None:
        self._shutdown.set()
        if self._release_timer is not None:
            self._release_timer.cancel()
            self._release_timer = None
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
        with self._lock:
            self._state = PTTState.IDLE

    def set_send_command(self, send_command: Callable[[str], None]) -> None:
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
        self.state_changed.emit(value.value)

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
        configured = self.key
        if configured.startswith("Key."):
            raw = configured[4:]
        elif configured.startswith("Key_"):
            raw = configured[4:]
        else:
            raw = configured
        return canonical == f"Key.{_normalize_key_name(raw)}"

    def _on_press(self, key) -> None:
        name = self._canonical(key)
        if not self._key_matches(name):
            return
        now = time.monotonic()
        last = self._last_press.get(name)
        if last is not None and (now - last) < _REPEAT_GUARD_S:
            return
        self._last_press[name] = now
        with self._lock:
            if self._state not in (PTTState.IDLE, PTTState.ERROR):
                return
            self._state = PTTState.CUE
        self.state_changed.emit(PTTState.CUE.value)
        self.play_sound("ptt_activate")
        self.send_command("press")
        # Fallback if the daemon never acknowledges the release/state.
        self._release_timer = threading.Timer(5.0, self._watchdog)
        self._release_timer.daemon = True
        self._release_timer.start()

    def _on_release(self, key) -> None:
        name = self._canonical(key)
        if not self._key_matches(name):
            return
        with self._lock:
            if self._state in (PTTState.CUE, PTTState.RECORDING, PTTState.TRANSCRIBING,
                               PTTState.PROCESSING, PTTState.SPEAKING):
                self._state = PTTState.IDLE
        self.state_changed.emit(PTTState.IDLE.value)
        self.play_sound("ptt_deactivate")
        self.send_command("release")

    def _watchdog(self) -> None:
        with self._lock:
            if self._state == PTTState.IDLE:
                return
            self._state = PTTState.ERROR
        self.state_changed.emit(PTTState.ERROR.value)
        self.error.emit("Push-to-Talk daemon did not respond in time.")

    def _on_release_timeout(self) -> None:
        self._watchdog()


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
