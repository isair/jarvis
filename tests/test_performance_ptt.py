"""PTT requests publish performance only after real playback completes."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np

from jarvis import daemon
from jarvis.config import get_default_config
from jarvis.listening.ptt_engine import PTTState, PushToTalkEngine
from jarvis.performance import PerformanceTracker


class PlaybackTTS:
    """TTS double that reports synthesis, download and real playback time."""

    enabled = True

    def __init__(self) -> None:
        self.started = threading.Event()
        self.finish = threading.Event()
        self.all_finished = threading.Event()

    def speak(self, text, terminal_callback=None, cancellation_event=None,
              performance=None, **kwargs):
        self.started.set()

        def _play():
            try:
                if performance is not None:
                    performance.add_phase("tts_synthesis", 10)
                    performance.add_phase("audio_download", 5)
                    performance.mark_playback_start()
                    started = time.perf_counter()
                assert self.finish.wait(timeout=5.0), "test did not release playback"
                if performance is not None:
                    performance.add_phase(
                        "playback", (time.perf_counter() - started) * 1000.0
                    )
                    performance.mark_playback_end()
                if terminal_callback is not None:
                    terminal_callback("completed")
            finally:
                self.all_finished.set()

        threading.Thread(target=_play, daemon=True).start()
        return None


def _make_ptt(tts):
    ptt = object.__new__(PushToTalkEngine)
    ptt._lock = threading.Lock()
    ptt._state = PTTState.IDLE
    ptt._speech_pending = False
    ptt._tts = tts
    ptt.mode = "push_to_talk"
    ptt.cfg = SimpleNamespace(sample_rate=16000)
    ptt.stt_manager = SimpleNamespace(transcribe_ptt=lambda audio, cfg: "Hallo")
    ptt._pause_vosk = lambda reason, paused: None
    ptt._emit = lambda *args, **kwargs: None
    ptt._activation_timer = None
    ptt._confirm_timer = None
    ptt._held = threading.Event()
    ptt._stream = None
    ptt._chunks = []
    ptt._recording_started = False
    ptt._rgb_callback = None
    return ptt


def test_ptt_performance_publishes_only_after_playback(monkeypatch, tmp_path):
    from jarvis.performance import get_performance_tracker

    tts = PlaybackTTS()
    ptt = _make_ptt(tts)
    tracker = PerformanceTracker(
        store_path=tmp_path / "perf.json",
        log_path=tmp_path / "perf.jsonl",
    )
    monkeypatch.setattr("jarvis.performance.get_performance_tracker", lambda: tracker)
    monkeypatch.setattr(daemon, "_global_tts_engine", tts)
    monkeypatch.setattr(daemon, "_global_cfg", SimpleNamespace(**get_default_config()))
    monkeypatch.setattr(daemon, "_global_db", object())
    monkeypatch.setattr(daemon, "_global_dialogue_memory", SimpleNamespace())

    ptt._transcribe_worker(np.zeros(1600, dtype=np.float32))

    deadline = time.time() + 5.0
    while ptt.state != PTTState.SPEAKING and time.time() < deadline:
        time.sleep(0.01)
    assert ptt.state == PTTState.SPEAKING
    # Nothing is published while audio is still playing.
    assert tracker.snapshot()["latest"] is None

    time.sleep(0.05)
    tts.finish.set()
    deadline = time.time() + 5.0
    while ptt.state != PTTState.IDLE and time.time() < deadline:
        time.sleep(0.01)
    assert ptt.state == PTTState.IDLE

    # The daemon worker finalizes the record just before notifying PTT; allow
    # for that final publish rather than racing it.
    deadline = time.time() + 3.0
    latest = None
    while time.time() < deadline:
        latest = tracker.snapshot()["latest"]
        if latest is not None:
            break
        time.sleep(0.01)
    assert latest is not None
    assert latest is not None
    assert latest["status"] == "completed"
    assert latest["total_response_ms"] is not None
    assert latest["total_response_ms"] >= latest["first_speech_ms"]
    assert latest["components"]["playback"]["ms"] > 0
    assert latest["components"]["tts_synthesis"]["ms"] >= 10