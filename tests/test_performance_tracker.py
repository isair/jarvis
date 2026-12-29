"""Per-request performance tracker and completion semantics."""

import json

import pytest

from jarvis.performance import (
    COMPONENTS,
    PerformanceRecord,
    PerformanceTracker,
    finish_performance_request,
)


def _completed_record() -> PerformanceRecord:
    record = PerformanceRecord(persist=False)
    record.mark_stt_end()
    record.mark_text_ready("hello world")
    record.add_phase("routing", 12)
    record.add_phase("tts_synthesis", 30)
    record.add_phase("audio_download", 5)
    record.mark_playback_start()
    record.add_phase("playback", 40)
    record.mark_playback_end()
    return record


def test_unrun_components_are_skipped_with_zero_ms():
    record = PerformanceRecord(persist=False)
    data = record.finish("completed")

    for name in COMPONENTS:
        assert data["components"][name] == {"ms": 0, "status": "skipped", "calls": 0}
    assert data["response_ms"] is None
    assert data["first_speech_ms"] is None
    assert data["total_response_ms"] is None


def test_total_response_requires_completed_playback():
    record = _completed_record()
    data = finish_performance_request(record, "completed")

    assert data["status"] == "completed"
    assert data["response_ms"] is not None
    assert data["first_speech_ms"] is not None
    assert data["total_response_ms"] is not None
    assert data["total_response_ms"] >= data["first_speech_ms"]
    assert data["total_response_ms"] >= data["response_ms"]
    assert data["components"]["playback"]["ms"] == 40
    assert data["components"]["tts_synthesis"]["ms"] == 30


def test_failed_or_cancelled_request_has_no_total_response_time():
    for status in ("failed", "cancelled"):
        record = _completed_record()
        data = finish_performance_request(record, status)
        assert data["status"] == status
        # Component timings may remain, but the successful total is withheld.
        assert data["total_response_ms"] is None
        assert data["total_request_ms"] is not None
        assert data["response_ms"] is not None


def test_finish_is_idempotent():
    record = _completed_record()
    first = finish_performance_request(record, "completed")
    second = finish_performance_request(record, "completed")
    assert first == second
    assert record.is_finished


def test_request_records_are_isolated():
    first = _completed_record()
    second = PerformanceRecord(persist=False)

    assert second.component_ms("routing") == 0
    assert second.component_status("routing") == "skipped"
    assert second.characters == 0

    finish_performance_request(first, "completed")
    assert second.component_ms("routing") == 0
    assert second.characters == 0


def test_failed_phase_is_marked_and_reraised():
    import time

    record = PerformanceRecord(persist=False)
    with pytest.raises(RuntimeError):
        with record.section("llm_generation"):
            time.sleep(0.01)
            raise RuntimeError("boom")

    assert record.component_status("llm_generation") == "failed"
    assert record.component_ms("llm_generation") > 0


def test_measure_returns_value_and_records_time():
    import time

    record = PerformanceRecord(persist=False)
    result = record.measure("planner", lambda value: (time.sleep(0.01), value * 2)[1], 21)
    assert result == 42
    assert record.component_status("planner") == "completed"
    assert record.component_ms("planner") > 0


def test_text_ready_counts_characters_and_words_without_storing_text():
    record = PerformanceRecord(persist=False)
    record.mark_text_ready("sommervertraulich text")
    data = record.finish("completed")
    assert data["characters"] == len("sommervertraulich text")
    assert data["words"] == 2
    assert "sommervertraulich" not in json.dumps(data)


def test_tracker_writes_atomic_snapshot_jsonl_and_averages(tmp_path):
    store = tmp_path / "performance.json"
    log = tmp_path / "performance.jsonl"
    tracker = PerformanceTracker(store_path=store, log_path=log)

    record = tracker.start()
    record.mark_stt_end()
    record.mark_text_ready("private answer text")
    record.add_phase("routing", 10)
    record.mark_playback_start()
    record.add_phase("playback", 20)
    record.mark_playback_end()
    finish_performance_request(record, "completed")

    snapshot = tracker.snapshot()
    assert snapshot["latest"]["request_id"] == record.request_id
    assert snapshot["latest"]["status"] == "completed"
    assert len(snapshot["history"]) == 1
    assert snapshot["averages"]["count"] == 1
    assert snapshot["averages"]["response_ms"] is not None

    assert not (store.with_suffix(store.suffix + ".tmp")).exists()
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    logged = json.loads(lines[0])
    assert logged["request_id"] == record.request_id
    assert "private answer text" not in log.read_text(encoding="utf-8")


def test_tracker_history_is_capped_and_averages_exclude_non_completed(tmp_path):
    store = tmp_path / "performance.json"
    log = tmp_path / "performance.jsonl"
    tracker = PerformanceTracker(store_path=store, log_path=log, history_size=20)

    for index in range(25):
        record = tracker.start()
        record.mark_stt_end()
        record.mark_text_ready(f"answer {index}")
        record.add_phase("routing", index + 1)
        finish_performance_request(record, "completed")

    snapshot = tracker.snapshot()
    assert len(snapshot["history"]) == 20
    assert snapshot["averages"]["count"] == 20

    cancelled = tracker.start()
    cancelled.mark_stt_end()
    cancelled.mark_text_ready("cancelled answer")
    cancelled.add_phase("routing", 100000)
    finish_performance_request(cancelled, "cancelled")

    snapshot = tracker.snapshot()
    assert snapshot["history"][-1]["status"] == "cancelled"
    assert snapshot["averages"]["count"] == 19
    assert snapshot["averages"]["response_ms"] is not None
    assert snapshot["averages"]["response_ms"] < 100000


def test_tracker_non_persisting_does_not_write(tmp_path):
    store = tmp_path / "performance.json"
    log = tmp_path / "performance.jsonl"
    tracker = PerformanceTracker(store_path=store, log_path=log)
    record = tracker.start(persist=False)
    record.mark_stt_end()
    record.mark_text_ready("answer")
    finish_performance_request(record, "completed")

    assert record.is_finished
    assert not store.exists()
    assert not log.exists()
    assert tracker.snapshot()["latest"] is None