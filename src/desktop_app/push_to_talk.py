"""Push-to-Talk speech mode.

A small, self-contained state machine that captures audio while a configured
global key is held, transcribes it with the existing faster-whisper stack and
hands the text to the Jarvis chat pipeline.

All audio/model work happens off the GUI thread. The controller never opens a
second microphone stream while the daemon listener is active; the caller is
responsible for pausing the daemon listener in PTT mode (see app integration).
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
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


# Key repeats from the OS must not re-trigger the mode.
_REPEAT_GUARD_S = 0.35


@dataclass
class PTTConfig:
    key: str = "Key.ctrl_r"
    cue_duration_s: float = 0.18
    sample_rate: int = 16000


class PushToTalkController(QObject):
    """Owns the global key listener, capture and Whisper transcription."""

    state_changed = pyqtSignal(str)
    transcript_ready = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, config: PTTConfig | None = None,
                 play_sound: Optional[Callable[[str], None]] = None,
                 submit_text: Optional[Callable[[str], None]] = None,
                 parent=None):
        super().__init__(parent)
        self._config = config or PTTConfig()
        self._play_sound = play_sound or (lambda _name: None)
        self._submit_text = submit_text
        self._state = PTTState.IDLE
        self._state_lock = threading.Lock()
        self._key_listener = None
        self._stream = None
        self._audio_chunks = []
        self._audio_lock = threading.Lock()
        self._release_event = threading.Event()
        self._recording_started = False
        self._cue_timer: Optional[threading.Timer] = None
        self._last_press_time: dict[str, float] = {}
        self._worker: Optional[threading.Thread] = None
        self._model = None
        self._model_key: Optional[str] = None
        self._shutdown = threading.Event()
        self._pynput_available = True

    # -- public API ---------------------------------------------------------

    @property
    def state(self) -> PTTState:
        with self._state_lock:
            return self._state

    def configure(self, key: str, cue_duration_s: float = 0.18) -> None:
        self._config.key = key
        self._config.cue_duration_s = max(0.02, float(cue_duration_s))

    def start(self) -> None:
        """Start the global key listener (idempotent)."""
        if self._key_listener is not None:
            return
        try:
            from pynput import keyboard
        except Exception as exc:
            self.error.emit(f"Global key monitoring unavailable: {exc}")
            return
        self._key_listener = keyboard.Listener(
            on_press=self._on_press, on_release=self._on_release
        )
        self._key_listener.start()

    def shutdown(self) -> None:
        self._shutdown.set()
        if self._cue_timer is not None:
            self._cue_timer.cancel()
            self._cue_timer = None
        self._stop_stream()
        if self._key_listener is not None:
            try:
                self._key_listener.stop()
            except Exception:
                pass
            self._key_listener = None
        self._set_state(PTTState.IDLE)

    def set_play_sound(self, play_sound: Callable[[str], None]) -> None:
        self._play_sound = play_sound

    def set_submit_text(self, submit_text: Callable[[str], None]) -> None:
        self._submit_text = submit_text

    # -- key handling -------------------------------------------------------

    def _canonical(self, key) -> str:
        # Duck-typed so tests and headless environments can exercise the
        # state machine without loading pynput/X.
        name = getattr(key, "name", None)
        char = getattr(key, "char", None)
        if name is not None and char is None:
            return f"Key.{name}"
        if char is not None:
            return f"char:{char}"
        return str(key)

    def _on_press(self, key) -> None:
        name = self._canonical(key)
        now = time.monotonic()
        last = self._last_press_time.get(name)
        # Ignore OS key-repeat; a genuine new press is always accepted.
        if last is not None and (now - last) < _REPEAT_GUARD_S:
            return
        self._last_press_time[name] = now
        if name != self._config.key:
            return
        with self._state_lock:
            if self._state not in (PTTState.IDLE, PTTState.ERROR):
                return
            self._release_event.clear()
            self._audio_chunks = []
            self._recording_started = False
            self._state = PTTState.CUE
        self.state_changed.emit(PTTState.CUE.value)
        self._play_sound("ptt_activate")
        self._cue_timer = threading.Timer(self._config.cue_duration_s, self._start_recording_after_cue)
        self._cue_timer.daemon = True
        self._cue_timer.start()

    def _on_release(self, key) -> None:
        name = self._canonical(key)
        if name != self._config.key:
            return
        self._release_event.set()
        with self._state_lock:
            abort_cue = self._state == PTTState.CUE and not self._recording_started
            recording = self._state == PTTState.RECORDING
            if abort_cue:
                self._cue_timer = None
                self._state = PTTState.IDLE
        if abort_cue:
            self.state_changed.emit(PTTState.IDLE.value)
        elif recording:
            self._stop_and_transcribe()

    def _start_recording_after_cue(self) -> None:
        if self._release_event.is_set():
            with self._state_lock:
                if self._state == PTTState.CUE:
                    self._cue_timer = None
                    self._set_state(PTTState.IDLE)
            return
        self._begin_recording()

    def _begin_recording(self) -> None:
        try:
            import numpy as np
            import sounddevice as sd
        except Exception as exc:
            self.error.emit(f"Audio capture unavailable: {exc}")
            self._set_state(PTTState.ERROR)
            return
        try:
            from jarvis.config import load_settings
            cfg = load_settings()
            device = str(getattr(cfg, "voice_device", "") or "").strip() or None
            device_kwargs = {"device": device} if device else {}
            self._audio_chunks = []
            self._stream = sd.InputStream(
                samplerate=self._config.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=480,
                callback=self._audio_callback,
                **device_kwargs,
            )
            # Mark as recording before starting so a concurrent release
            # cannot leave an open stream behind.
            with self._state_lock:
                self._recording_started = True
            self._stream.start()
            with self._state_lock:
                self._cue_timer = None
                self._set_state(PTTState.RECORDING)
        except Exception as exc:
            self.error.emit(f"Could not start microphone: {exc}")
            self._set_state(PTTState.ERROR)

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            # Non-fatal input overflow; keep collecting.
            pass
        with self._audio_lock:
            self._audio_chunks.append(indata.copy())

    def _stop_stream(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass

    def _stop_and_transcribe(self) -> None:
        self._stop_stream()
        with self._audio_lock:
            chunks = list(self._audio_chunks)
            self._audio_chunks = []
        audio = None
        if chunks:
            import numpy as np
            audio = np.concatenate(chunks, axis=0).flatten()
        if audio is None or len(audio) < int(0.08 * self._config.sample_rate):
            self._set_state(PTTState.IDLE)
            return
        self._set_state(PTTState.TRANSCRIBING)
        self._worker = threading.Thread(
            target=self._transcribe_and_submit, args=(audio,), daemon=True
        )
        self._worker.start()

    def _transcribe_and_submit(self, audio) -> None:
        try:
            text = self._transcribe(audio)
            if not text or not text.strip():
                self._set_state(PTTState.IDLE)
                return
            self.transcript_ready.emit(text)
            if self._submit_text is not None:
                self._set_state(PTTState.PROCESSING)
                self._submit_text(text)
                self._set_state(PTTState.SPEAKING)
                # The reply engine owns TTS/processing; return to idle shortly
                # after submission so a new press can begin.
                threading.Timer(0.8, lambda: self._set_state(PTTState.IDLE)).start()
            else:
                self._set_state(PTTState.IDLE)
        except Exception as exc:
            self.error.emit(str(exc))
            self._set_state(PTTState.ERROR)

    def _transcribe(self, audio) -> str:
        try:
            from jarvis.config import load_settings
            cfg = load_settings()
            model_name = str(getattr(cfg, "whisper_model", "small") or "small")
            device = str(getattr(cfg, "whisper_device", "auto") or "auto")
            compute_type = str(getattr(cfg, "whisper_compute_type", "int8") or "int8")
            if device == "auto":
                device = "cuda" if self._cuda_available() else "cpu"
            if device == "cuda" and not self._cuda_available():
                device = "cpu"
            cache_key = (model_name, device, compute_type)
            if self._model is None or self._model_key != cache_key:
                from jarvis.listening.listener import _load_faster_whisper_model
                self._model = _load_faster_whisper_model(
                    model_name, device=device, compute_type=compute_type,
                    cpu_threads=max(1, min(4, (os.cpu_count() or 4))),
                )
                self._model_key = cache_key
            segments, _info = self._model.transcribe(
                audio, language="de", beam_size=1,
                condition_on_previous_text=False, without_timestamps=True,
                vad_filter=False,
            )
            return "".join(seg.text for seg in segments).strip()
        except Exception as exc:
            raise RuntimeError(f"Whisper unavailable or transcription failed: {exc}") from exc

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import ctranslate2
            return bool(ctranslate2.get_cuda_device_count())
        except Exception:
            return False

    def _set_state(self, state: PTTState) -> None:
        with self._state_lock:
            if self._state == state:
                return
            self._state = state
        self.state_changed.emit(state.value)


def format_pynput_key(name: str) -> str:
    """Human-readable label for a stored pynput key name."""
    if name.startswith("char:"):
        char = name[5:]
        return f"'{char}'"
    if name.startswith("Key."):
        return name[4:].replace("_", " ").title()
    return name.replace("_", " ").title()


def key_matches(stored: str, pressed) -> bool:
    from desktop_app.push_to_talk import PushToTalkController
    # Reuse the canonicalisation without instantiating the controller.
    name = getattr(pressed, "name", None)
    char = getattr(pressed, "char", None)
    if name is not None and char is None:
        current = f"Key.{name}"
    elif char is not None:
        current = f"char:{char}"
    else:
        current = str(pressed)
    return current == stored
