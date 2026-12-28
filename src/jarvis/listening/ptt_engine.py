"""In-daemon Push-to-Talk engine with an immediate activation cue.

Protocol (stdin from desktop):
  __PTT_PRESS__:          start activation cue (no artificial hold)
  __PTT_RELEASE__:        cancel/stop capture
  __PTT_CONFIRM__:{"phase":"activation"|"deactivation"}  sound finished
  __PTT_MODE__:{"mode":"push_to_talk"|"wake_word"}        runtime mode switch

The daemon owns audio and Whisper; the desktop owns key capture and sound
playback acknowledgement. Recording starts only after the desktop confirms the
activation cue completed. The reply is spoken through the daemon's shared TTS
engine; the engine returns to IDLE only after playback finishes.
"""

from __future__ import annotations

import json
import threading
from enum import Enum
from typing import Optional

import numpy as np

from ..debug import debug_log
from ..mic_level import normalize_mic_level, update_mic_level
from ..performance import finish_performance_request, start_performance_request


class PTTState(str, Enum):
    IDLE = "IDLE"
    ACTIVATION_SOUND = "ACTIVATION_SOUND"
    RECORDING = "RECORDING"
    DEACTIVATION_SOUND = "DEACTIVATION_SOUND"
    TRANSCRIBING = "TRANSCRIBING"
    PROCESSING = "PROCESSING"
    SPEAKING = "SPEAKING"
    ERROR = "ERROR"


class PushToTalkEngine:
    # If the desktop never acknowledges the activation cue (e.g. it crashed),
    # abort instead of leaving the engine stuck in ACTIVATION_SOUND. This is
    # a failure watchdog, not a delay in the normal press path.
    _ACTIVATION_CONFIRM_TIMEOUT_S = 5.0

    def __init__(self, cfg, stt_manager, voice_thread=None, emit=None,
                 tts=None, rgb_callback=None):
        self.cfg = cfg
        self.stt_manager = stt_manager
        self.voice_thread = voice_thread
        self._emit = emit or (lambda _type, _data: None)
        self._tts = tts
        # Optional RGB callback: receives (jarvis_state_str). Called on
        # state transitions when the RGB manager is active.
        self._rgb_callback = rgb_callback
        self._lock = threading.RLock()
        self._state = PTTState.IDLE
        self._held = threading.Event()
        self._stream = None
        self._chunks = []
        self._recording_started = False
        self._confirm_timer: Optional[threading.Timer] = None
        self._activation_timer: Optional[threading.Timer] = None
        self._speech_pending = False
        self._worker = None
        self._performance = None
        self._performance_finalized = True
        self._performance_submitted = False
        configured_mode = str(getattr(cfg, "voice_control_mode", "wake_word") or "wake_word").lower()
        self.mode = "push_to_talk" if configured_mode in ("ptt", "push_to_talk", "push-to-talk") else "wake_word"
        self.activation_s = float(getattr(cfg, "ptt_activation_sound_s", 0.16) or 0.16)
        self.deactivation_s = float(getattr(cfg, "ptt_deactivation_sound_s", 0.14) or 0.14)
        if self.mode == "push_to_talk":
            # PTT mode must be silent before the first key press.
            self._pause_all_vosk(True)

    def _ensure_performance(self):
        """Create/reuse the request record for the current PTT utterance."""
        performance = getattr(self, "_performance", None)
        finalized = getattr(self, "_performance_finalized", True)
        if performance is not None and not finalized and not performance.is_finished:
            return performance
        self._performance = start_performance_request()
        self._performance_finalized = False
        self._performance_submitted = False
        return self._performance

    def _stop_recording_phase(self) -> None:
        performance = getattr(self, "_performance", None)
        finalized = getattr(self, "_performance_finalized", True)
        if performance is not None and not finalized:
            performance.stop_phase("ptt_recording", "completed")

    def _finalize_performance(self, status: str,
                              error_type: Optional[str] = None) -> None:
        performance = getattr(self, "_performance", None)
        if performance is None or getattr(self, "_performance_finalized", True):
            return
        self._performance_finalized = True
        finish_performance_request(performance, status, error_type)
        self._performance = None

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
        # RGB state update (best-effort)
        if self._rgb_callback is not None:
            try:
                # Map PTT states to Jarvis RGB states
                state_map = {
                    "IDLE": "idle",
                    "ACTIVATION_SOUND": "listening",
                    "RECORDING": "listening",
                    "DEACTIVATION_SOUND": "thinking",
                    "TRANSCRIBING": "thinking",
                    "PROCESSING": "thinking",
                    "SPEAKING": "speaking",
                    "ERROR": "error",
                }
                self._rgb_callback(state_map.get(state.value, "idle"))
            except Exception:
                pass

    def _pause_vosk(self, reason: str, paused: bool) -> None:
        voice = self.voice_thread
        if voice is None:
            return
        try:
            voice.set_capture_paused(reason, paused)
        except Exception as exc:
            debug_log(f"PTT could not pause Vosk ({reason}): {exc}", "ptt")

    def _pause_all_vosk(self, paused: bool) -> None:
        self._pause_vosk("mode_ptt", paused)
        self._pause_vosk("ptt", paused)

    def set_mode(self, mode: str) -> None:
        mode = str(mode or "wake_word").lower()
        mode = "push_to_talk" if mode in ("ptt", "push_to_talk", "push-to-talk") else "wake_word"
        with self._lock:
            self.mode = mode
            for timer in (self._activation_timer, self._confirm_timer):
                if timer is not None:
                    timer.cancel()
            self._activation_timer = None
            self._confirm_timer = None
        if mode == "push_to_talk":
            # Stop any active capture and keep Vosk permanently quiet.
            voice = self.voice_thread
            if voice is not None and hasattr(voice, "set_speech_mode"):
                try:
                    voice.set_speech_mode("push_to_talk")
                except Exception:
                    pass
            self._held.set()
            self._stop_stream()
            self._pause_all_vosk(True)
            self._set_state(PTTState.IDLE)
        else:
            voice = self.voice_thread
            if voice is not None and hasattr(voice, "set_speech_mode"):
                try:
                    voice.set_speech_mode("wake_word")
                except Exception:
                    pass
            self._pause_all_vosk(False)
            self._set_state(PTTState.IDLE)

    def press(self) -> None:
        with self._lock:
            if self._state not in (PTTState.IDLE, PTTState.ERROR):
                debug_log(f"[PTT-ENGINE] press ignored in state {self._state.value}", "ptt")
                return
            self._held.set()
            self._chunks = []
            self._recording_started = False
            self._speech_pending = False
            # The cue starts immediately; the daemon must not delay it.
            self._set_state(PTTState.ACTIVATION_SOUND)
        debug_log("[PTT-ENGINE] press accepted; activation cue started", "ptt")
        self._emit("status", {"state": PTTState.ACTIVATION_SOUND.value})
        self._pause_vosk("ptt", True)
        self._activation_timer = threading.Timer(
            self._ACTIVATION_CONFIRM_TIMEOUT_S, self._confirm_activation_timeout)
        self._activation_timer.daemon = True
        self._activation_timer.start()

    def release(self) -> None:
        self._held.clear()
        with self._lock:
            state = self._state
            abort = False
            recording = False
            recovered = False
            if state == PTTState.ACTIVATION_SOUND:
                if self._activation_timer is not None:
                    self._activation_timer.cancel()
                    self._activation_timer = None
                self._set_state(PTTState.IDLE)
                abort = True
            elif state == PTTState.RECORDING:
                self._recording_started = False
                self._set_state(PTTState.DEACTIVATION_SOUND)
                recording = True
            elif state == PTTState.ERROR:
                self._set_state(PTTState.IDLE)
                recovered = True
        if abort:
            debug_log("[PTT-ENGINE] key released during activation cue; aborted", "ptt")
            self._emit("status", {"state": PTTState.IDLE.value})
            self._resume_vosk_for_mode()
            return
        if recording:
            debug_log("[PTT-ENGINE] key released; recording stopped", "ptt")
            self._stop_stream()
            self._emit("status", {"state": PTTState.DEACTIVATION_SOUND.value})
            # Safety timeout: if the desktop never acknowledges the sound,
            # proceed with transcription instead of hanging.
            self._confirm_timer = threading.Timer(3.0, self._confirm_deactivation_timeout)
            self._confirm_timer.daemon = True
            self._confirm_timer.start()
            return
        if recovered:
            debug_log("[PTT-ENGINE] release recovered the engine from ERROR", "ptt")
            self._emit("status", {"state": PTTState.IDLE.value})
            self._resume_vosk_for_mode()
            return
        if state == PTTState.IDLE:
            debug_log("[PTT-ENGINE] duplicate release ignored", "ptt")
            return
        debug_log(f"[PTT-ENGINE] release ignored in state {state.value} "
                  "(transcription or playback in progress)", "ptt")

    def _confirm_activation_timeout(self) -> None:
        with self._lock:
            if self._state != PTTState.ACTIVATION_SOUND:
                return
            self._set_state(PTTState.IDLE)
        debug_log("[PTT-ENGINE] activation cue was not confirmed; aborted", "ptt")
        self._emit("status", {"state": PTTState.IDLE.value})
        self._resume_vosk_for_mode()

    def confirm(self, phase: str) -> None:
        if phase == "activation":
            with self._lock:
                if self._state != PTTState.ACTIVATION_SOUND or not self._held.is_set():
                    return
                if self._activation_timer is not None:
                    self._activation_timer.cancel()
                    self._activation_timer = None
                self._set_state(PTTState.RECORDING)
            debug_log("[PTT-ENGINE] activation cue finished; recording", "ptt")
            self._start_recording()
        elif phase == "deactivation":
            with self._lock:
                if self._state != PTTState.DEACTIVATION_SOUND:
                    return
                if self._confirm_timer is not None:
                    self._confirm_timer.cancel()
                    self._confirm_timer = None
                self._set_state(PTTState.TRANSCRIBING)
            debug_log("[PTT-ENGINE] deactivation cue finished; transcription started", "ptt")
            self._transcribe_and_submit()

    def _confirm_deactivation_timeout(self) -> None:
        with self._lock:
            if self._state != PTTState.DEACTIVATION_SOUND:
                return
            self._set_state(PTTState.TRANSCRIBING)
        debug_log("[PTT-ENGINE] deactivation cue was not confirmed; transcribing anyway", "ptt")
        self._transcribe_and_submit()

    def _start_recording(self) -> None:
        try:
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
            self._ensure_performance().start_phase("ptt_recording")
            with self._lock:
                self._set_state(PTTState.RECORDING)
            debug_log("[PTT-ENGINE] recording started", "ptt")
            self._emit("status", {"state": PTTState.RECORDING.value})
        except Exception as exc:
            with self._lock:
                self._recording_started = False
            self._fail(f"Could not start microphone: {exc}")

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        try:
            audio = np.asarray(indata, dtype=np.float64)
            rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
            update_mic_level(normalize_mic_level(rms))
        except Exception:
            pass
        with self._lock:
            self._chunks.append(indata.copy())

    def _stop_stream(self) -> None:
        self._stop_recording_phase()
        update_mic_level(0.0)
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass

    def _transcribe_and_submit(self) -> None:
        with self._lock:
            chunks = list(self._chunks)
            self._chunks = []
        audio = None
        if chunks:
            import numpy as np
            audio = np.concatenate(chunks, axis=0).flatten()
        sample_rate = int(getattr(self.cfg, "sample_rate", 16000))
        if audio is None or len(audio) < int(0.08 * sample_rate):
            debug_log("[PTT-ENGINE] audio too short; discarding", "ptt")
            if self._performance is not None and not self._performance.is_finished:
                self._finalize_performance("cancelled")
            self._set_state(PTTState.IDLE)
            self._resume_vosk_for_mode()
            return
        self._set_state(PTTState.TRANSCRIBING)
        debug_log("[PTT-ENGINE] transcription started", "ptt")
        self._worker = threading.Thread(target=self._transcribe_worker, args=(audio,), daemon=True)
        self._worker.start()

    def _speech_started(self) -> None:
        self._speech_pending = True
        self._set_state(PTTState.SPEAKING)
        print("[PTT] TTS synthesis started", flush=True)
        debug_log("[PTT-ENGINE] TTS playback started", "ptt")

    def _speech_finished(self, outcome: str) -> None:
        self._speech_pending = False
        suffix = "finished" if outcome == "completed" else f"failed: {outcome}"
        print(f"[PTT] TTS playback {suffix}", flush=True)
        debug_log(f"[PTT-ENGINE] TTS playback finished ({outcome})", "ptt")
        self._set_state(PTTState.IDLE)
        self._resume_vosk_for_mode()

    def _complete(self, reply) -> None:
        # The reply may still be in the TTS queue. Wait for the terminal
        # callback so IDLE means "answer finished playing", not "generated".
        if self._speech_pending:
            return
        if self._tts is not None and getattr(self._tts, "enabled", False):
            # TTS enabled but no speech started (e.g. cancelled before output).
            self._speech_pending = False
        self._set_state(PTTState.IDLE)
        self._resume_vosk_for_mode()
        spoken = self._tts is not None and getattr(self._tts, "enabled", False)
        debug_log(f"[PTT-ENGINE] reply complete (spoken={spoken})", "ptt")
        # The daemon worker finalizes the record before calling on_complete;
        # release the PTT-side reference so the next press gets a new request.
        self._performance_finalized = True
        self._performance = None
        self._performance_submitted = False

    def _transcribe_worker(self, audio) -> None:
        record = getattr(self, "_performance", None)
        if record is None:
            record = self._ensure_performance()
        record.start_phase("stt")
        try:
            text = self.stt_manager.transcribe_ptt(audio, self.cfg)
        except Exception as exc:
            record.stop_phase("stt", "failed")
            self._finalize_performance("failed", type(exc).__name__)
            self._fail(str(exc))
            return
        record.stop_phase("stt", "completed")
        record.mark_stt_end()
        debug_log(f"[PTT-ENGINE] transcription finished "
                  f"({len((text or '').strip())} chars)", "ptt")
        if not text or not text.strip():
            self._finalize_performance("cancelled")
            self._set_state(PTTState.IDLE)
            self._resume_vosk_for_mode()
            return
        self._emit("transcript", {"text": text})
        self._set_state(PTTState.PROCESSING)
        from ..daemon import submit_text_query

        def _busy():
            self._fail("Jarvis is busy; try again shortly.")

        try:
            self._performance_submitted = True
            submit_text_query(
                text,
                on_complete=self._complete,
                on_busy=_busy,
                on_speech_started=self._speech_started,
                on_speech_finished=self._speech_finished,
                performance=record,
            )
        except Exception as exc:
            self._performance_submitted = False
            self._finalize_performance("failed", type(exc).__name__)
            self._fail(str(exc))

    def _resume_vosk_for_mode(self) -> None:
        # In PTT mode Vosk must stay paused; only wake-word mode listens.
        if self.mode == "push_to_talk":
            self._pause_vosk("ptt", False)
            self._pause_vosk("mode_ptt", True)
        else:
            self._pause_vosk("ptt", False)
            self._pause_vosk("mode_ptt", False)

    def _fail(self, message: str) -> None:
        performance = getattr(self, "_performance", None)
        submitted = getattr(self, "_performance_submitted", False)
        if (performance is not None and not submitted
                and not performance.is_finished):
            self._finalize_performance("cancelled")
        self._stop_stream()
        for timer in (self._activation_timer, self._confirm_timer):
            if timer is not None:
                timer.cancel()
        self._activation_timer = None
        self._confirm_timer = None
        with self._lock:
            self._recording_started = False
        debug_log(f"PTT error: {message}", "ptt")
        self._emit("error", {"message": message})
        self._set_state(PTTState.IDLE)
        self._resume_vosk_for_mode()

    def shutdown(self) -> None:
        performance = getattr(self, "_performance", None)
        if performance is not None and not performance.is_finished:
            self._finalize_performance("cancelled")
        self._held.set()
        for timer in (self._activation_timer, self._confirm_timer):
            if timer is not None:
                timer.cancel()
        self._activation_timer = None
        self._confirm_timer = None
        self._stop_stream()
        self._pause_all_vosk(False)
        self._set_state(PTTState.IDLE)


def parse_ptt_payload(line: str) -> tuple[str, dict] | None:
    """Parse an __PTT_... stdin line into (action, payload)."""
    prefixes = {
        "__PTT_PRESS__": "press",
        "__PTT_RELEASE__": "release",
        "__PTT_CONFIRM__": "confirm",
        "__PTT_MODE__": "mode",
    }
    for prefix, action in prefixes.items():
        if line.startswith(prefix):
            raw = line[len(prefix):].strip()
            try:
                return action, json.loads(raw) if raw else {}
            except Exception:
                return action, {}
    return None
