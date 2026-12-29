"""Engine instrumentation for the per-request performance record."""

import threading
import time
from types import SimpleNamespace

from jarvis.config import get_default_config
from jarvis.performance import PerformanceRecord, finish_performance_request
from jarvis.reply.engine import run_reply_engine


class FakeTTS:
    enabled = True

    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text, terminal_callback=None, cancellation_event=None,
              performance=None, **kwargs):
        self.spoken.append(text)
        if performance is not None:
            performance.add_phase("tts_synthesis", 12)
            performance.add_phase("audio_download", 7)
            performance.mark_playback_start()
            time.sleep(0.005)
            performance.add_phase("playback", 25)
            performance.mark_playback_end()
        if terminal_callback is not None:
            terminal_callback("completed")


def test_engine_records_executed_phases_and_tts_timings():
    cfg = SimpleNamespace(**get_default_config())
    tts = FakeTTS()
    record = PerformanceRecord(persist=False)
    record.mark_stt_end()

    reply = run_reply_engine(
        db=None,
        cfg=cfg,
        tts=tts,
        text="Hallo",
        dialogue_memory=None,
        language="de",
        performance=record,
    )

    assert reply
    assert tts.spoken
    assert record.speech_outcome == "completed"
    # Callers own the record lifecycle; the engine must not publish it early.
    assert not record.is_finished

    data = finish_performance_request(record, "completed")
    assert data["status"] == "completed"
    assert data["components"]["routing"]["status"] == "completed"
    assert data["components"]["tts_synthesis"]["ms"] >= 12
    assert data["components"]["audio_download"]["ms"] >= 7
    assert data["components"]["playback"]["ms"] >= 25
    assert data["response_ms"] is not None
    assert data["first_speech_ms"] is not None
    assert data["total_response_ms"] is not None
    assert data["total_response_ms"] >= data["first_speech_ms"]

    for component in data["components"].values():
        if component["status"] == "skipped":
            assert component["ms"] == 0
            assert component["calls"] == 0
        else:
            assert component["ms"] >= 0


def test_engine_owned_record_is_finalized_without_caller_record():
    cfg = SimpleNamespace(**get_default_config())
    reply = run_reply_engine(
        db=None,
        cfg=cfg,
        tts=FakeTTS(),
        text="Hallo",
        dialogue_memory=None,
        language="de",
    )
    assert reply


def test_caller_owned_cancelled_request_has_no_success_times():
    cfg = SimpleNamespace(**get_default_config())
    record = PerformanceRecord(persist=False)
    record.mark_stt_end()
    cancel_event = threading.Event()
    cancel_event.set()

    reply = run_reply_engine(
        db=None,
        cfg=cfg,
        tts=FakeTTS(),
        text="Hallo",
        dialogue_memory=None,
        language="de",
        cancel_event=cancel_event,
        performance=record,
    )

    assert reply is None
    assert not record.is_finished
    data = finish_performance_request(record, "cancelled")
    assert data["status"] == "cancelled"
    assert data["total_response_ms"] is None
    assert data["total_request_ms"] is not None