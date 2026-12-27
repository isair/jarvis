"""In-daemon Push-to-Talk engine.

The daemon owns the only Whisper instance (or borrows the listener's registered
instance) and the only Vosk listener. PTT pauses Vosk around capture and hands
the transcript to the existing reply engine.
"""

from __future__ import annotations

import json
import threading
import time
from enum import Enum
from typing import Any, Optional

from ..debug import debug_log


class PTTState(str, Enum):
    IDLE = "IDLE"
    CUE = "CUE"
    RECORDING = "RECORDING"
    TRANSCRIBING = "TRANSCRIBING"
    PROCESSING = "PROCESSING"
    SPEAKING = "SPEAKING"
    ERROR = "ERROR"


class PushToTalkEngine:
    def __init__(self, cfg, stt_manager, voice_thread=None, emit=None):
        self.cfg = cfg
        self.stt_manager = stt_manager
        self.voice_thread = voice_thread
        self._emit = emit or (lambda _type, _data: None)
        self._state = PTTState.IDLE
        self._lock = threading.RLock()
        self._held = threading.Event()
        self._stream = None
        self._chunks = []
        self._recording_started = False
        self._cue_timer = None
        self._worker = None
        self._cue_s = float(getattr(cfg, "push_to_talk_cue_s", 0.18) or 0.18)

    @property
    def state(self) -> PTTState:
        with self._lock:
            return self._state

    def _set_state(self, state: PTTState) -> None:
        with self._lock:
            if self._state == state:
                return
            self._state = state
        debug_log(f"PTT state: {state.value}", "ptt")
        self._emit("status", {"state": state.value})

    def _pause_vosk(self, paused: bool) -> None:
        voice = self.voice_thread
        if voice is None:
            return
        try:
            voice.set_capture_paused("ptt", paused)
        except Exception as exc:
            debug_log(f"PTT could not pause Vosk: {exc}", "ptt")

    def press(self) -> None:
        with self._lock:
            if self._state not in (PTTState.IDLE, PTTState.ERROR):
                return
            self._held.clear()
            self._chunks = []
            self._recording_started = False
            self._state = PTTState.CUE
        self._emit("status", {"state": PTTState.CUE.value})
        self._pause_vosk(True)
        self._cue_timer = threading.Timer(max(0.02, self._cue_s), self._start_recording)
        self._cue_timer.daemon = True
        self._cue_timer.start()

    def release(self) -> None:
        self._held.set()
        with self._lock:
            abort = self._state == PTTState.CUE and not self._recording_started
            recording = self._state == PTTState.RECORDING
            if abort:
                self._cue_timer = None
                self._state = PTTState.IDLE
        if abort:
            self._emit("status", {"state": PTTState.IDLE.value})
            self._resume_vosk()
            return
        if recording:
            self._stop_and_transcribe()

    def _start_recording(self) -> None:
        if self._held.is_set():
            with self._lock:
                if self._state == PTTState.CUE:
                    self._cue_timer = None
                    self._state = PTTState.IDLE
            self._emit("status", {"state": PTTState.IDLE.value})
            self._resume_vosk()
            return
        try:
            import numpy as np  # noqa: F401
            import sounddevice as sd
        except Exception as exc:
            self._fail(f"Audio capture unavailable: {exc}")
            return
        try:
            device = str(getattr(self.cfg, "voice_device", "") or "").strip() or None
            kwargs = {"device": device} if device else {}
            self._chunks = []
            self._stream = sd.InputStream(
                samplerate=int(getattr(self.cfg, "sample_rate", 16000)),
                channels=1, dtype="float32", blocksize=480,
                callback=self._audio_callback, **kwargs,
            )
            with self._lock:
                self._recording_started = True
            self._stream.start()
            with self._lock:
                self._cue_timer = None
                self._state = PTTState.RECORDING
            self._emit("status", {"state": PTTState.RECORDING.value})
        except Exception as exc:
            with self._lock:
                self._recording_started = False
            self._fail(f"Could not start microphone: {exc}")

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        with self._lock:
            self._chunks.append(indata.copy())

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

    def release_and_transcribe(self) -> None:
        self._stop_stream()
        with self._lock:
            chunks = list(self._chunks)
            self._chunks = []
        audio = None
        if chunks:
            import numpy as np
            audio = np.concatenate(chunks, axis=0).flatten()
        if audio is None or len(audio) < int(0.08 * getattr(self.cfg, "sample_rate", 16000)):
            self._set_state(PTTState.IDLE)
            self._resume_vosk()
            return
        self._set_state(PTTState.TRANSCRIBING)
        self._worker = threading.Thread(target=self._transcribe_and_submit, args=(audio,), daemon=True)
        self._worker.start()

    # Kept as the release() implementation for explicit callers.
    _stop_and_transcribe = release_and_transcribe

    def _transcribe_and_submit(self, audio) -> None:
        try:
            text = self.stt_manager.transcribe_ptt(audio, self.cfg)
            if not text or not text.strip():
                self._set_state(PTTState.IDLE)
                self._resume_vosk()
                return
            self._emit("transcript", {"text": text})
            self._set_state(PTTState.PROCESSING)
            from ..daemon import submit_text_query

            def _complete(reply):
                self._set_state(PTTState.IDLE)
                self._resume_vosk()

            def _busy():
                self._fail("Jarvis is busy; try again shortly.")

            submit_text_query(text, on_complete=_complete, on_busy=_busy)
        except Exception as exc:
            self._fail(str(exc))

    def _resume_vosk(self) -> None:
        self._pause_vosk(False)

    def _fail(self, message: str) -> None:
        self._stop_stream()
        with self._lock:
            self._recording_started = False
        debug_log(f"PTT error: {message}", "ptt")
        self._emit("error", {"message": message})
        self._set_state(PTTState.IDLE)
        self._resume_vosk()

    def shutdown(self) -> None:
        self._held.set()
        if self._cue_timer is not None:
            self._cue_timer.cancel()
            self._cue_timer = None
        self._stop_stream()
        self._resume_vosk()
        self._set_state(PTTState.IDLE)
