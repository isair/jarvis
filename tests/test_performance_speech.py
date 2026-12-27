"""Chunked TTS accumulation and cancellation semantics in the tracker."""

from __future__ import annotations

import threading
import time

from jarvis.output.tts import speak_full_reply
from jarvis.performance import PerformanceRecord, finish_performance_request


LONG_TEXT = (
    "Das ist der erste Satz einer längeren Antwort mit mehreren Absätzen. "
    "Der zweite Satz folgt mit weiteren Details und Beispielen für den Test. "
    "Und der dritte Satz schließt die Liste ab und liefert noch mehr Inhalt."
)


class RecordingTTS:
    enabled = True

    def __init__(self) -> None:
        self.chunks: list[str] = []

    def speak(self, text, terminal_callback=None, cancellation_event=None,
              performance=None, **kwargs):
        self.chunks.append(text)
        if performance is not None:
            performance.add_phase("tts_synthesis", 5)
            performance.add_phase("audio_download", 2)
            performance.mark_playback_start()
            time.sleep(0.002)
            performance.add_phase("playback", 10)
            performance.mark_playback_end()
        if terminal_callback is not None:
            terminal_callback("completed")


class CancellingAfterFirstTTS(RecordingTTS):
    def __init__(self, cancel_event: threading.Event) -> None:
        super().__init__()
        self.cancel_event = cancel_event
        self.calls = 0

    def speak(self, text, terminal_callback=None, cancellation_event=None,
              performance=None, **kwargs):
        self.calls += 1
        self.chunks.append(text)
        if performance is not None:
            performance.add_phase("tts_synthesis", 5)
            performance.add_phase("audio_download", 2)
            performance.mark_playback_start()
            started = time.perf_counter()
        if self.calls == 1:
            def _request_cancel():
                time.sleep(0.05)
                self.cancel_event.set()
            threading.Thread(target=_request_cancel, daemon=True).start()
        else:
            self.cancel_event.wait(timeout=2.0)
        if performance is not None:
            performance.add_phase("playback", (time.perf_counter() - started) * 1000.0)
            performance.mark_playback_end()
        if terminal_callback is not None:
            terminal_callback(
                "cancelled"
                if self.cancel_event.is_set() and self.calls > 1
                else "completed"
            )
        return None


def test_chunked_tts_accumulates_components_and_total_response():
    tts = RecordingTTS()
    record = PerformanceRecord(persist=False)
    record.mark_stt_end()

    outcome = speak_full_reply(
        tts,
        LONG_TEXT,
        performance=record,
        max_chunk_chars=80,
        min_chunk_chars=40,
    )

    assert outcome == "completed"
    assert len(tts.chunks) > 1
    data = finish_performance_request(record, "completed")
    assert data["components"]["tts_synthesis"]["calls"] == len(tts.chunks)
    assert data["components"]["audio_download"]["calls"] == len(tts.chunks)
    assert data["components"]["playback"]["calls"] == len(tts.chunks)
    assert data["total_response_ms"] is not None
    assert data["total_response_ms"] >= data["first_speech_ms"]


def test_cancelled_chunked_reply_withholds_total_response():
    cancel_event = threading.Event()
    tts = CancellingAfterFirstTTS(cancel_event)
    record = PerformanceRecord(persist=False)
    record.mark_stt_end()

    outcome = speak_full_reply(
        tts,
        LONG_TEXT,
        cancellation_event=cancel_event,
        performance=record,
        max_chunk_chars=80,
        min_chunk_chars=40,
    )

    assert outcome == "cancelled"
    assert len(tts.chunks) >= 2
    data = finish_performance_request(record, "cancelled")
    assert data["status"] == "cancelled"
    assert data["total_response_ms"] is None
    assert data["components"]["playback"]["ms"] > 0