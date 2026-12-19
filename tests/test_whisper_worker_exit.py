"""The isolated Whisper worker must finish before its result can be used."""

import multiprocessing
import os
import time
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest

from jarvis.listening import model_download

pytestmark = pytest.mark.unit


def _slow_clean_worker(connection, model_name):
    status = os.environ["JARVIS_TEST_WHISPER_RESULT"]
    if status == "ready":
        connection.send(("ready", model_name, ""))
    else:
        connection.send(("error", "rate_limit", "HTTP 429"))
    connection.close()
    time.sleep(float(os.environ.get("JARVIS_TEST_WHISPER_EXIT_DELAY", "1.5")))


def _report_then_stall(connection, model_name):
    connection.send(("ready", model_name, ""))
    connection.close()
    time.sleep(30)


def _report_then_abort(connection, model_name):
    connection.send(("ready", model_name, ""))
    connection.close()
    os._exit(6)


@pytest.fixture
def complete_snapshot(tmp_path):
    for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.json"):
        (tmp_path / name).write_bytes(b"owned fixture")
    return tmp_path


@pytest.fixture
def no_surviving_worker():
    existing = {child.pid for child in multiprocessing.active_children()}
    yield
    assert {child.pid for child in multiprocessing.active_children()} <= existing


@pytest.mark.parametrize("status", ["ready", "error"])
def test_slow_clean_exit_retains_reported_result(
    status, complete_snapshot, no_surviving_worker, monkeypatch,
):
    monkeypatch.setenv("JARVIS_TEST_WHISPER_RESULT", status)
    monkeypatch.setattr(model_download, "_download_worker", _slow_clean_worker)

    if status == "ready":
        path = model_download._run_download_worker(str(complete_snapshot), timeout_sec=6)
        assert Path(path) == complete_snapshot
    else:
        with pytest.raises(model_download.ModelDownloadError) as outcome:
            model_download._run_download_worker("small", timeout_sec=6)
        assert outcome.value.category == "rate_limit"


def test_ready_result_has_a_separate_exit_grace(
    complete_snapshot, no_surviving_worker, monkeypatch,
):
    monkeypatch.setenv("JARVIS_TEST_WHISPER_RESULT", "ready")
    monkeypatch.setattr(model_download, "_download_worker", _slow_clean_worker)
    monkeypatch.setattr(model_download, "_WORKER_EXIT_GRACE_SEC", 0.1)

    with pytest.raises(model_download.ModelDownloadError) as outcome:
        model_download._run_download_worker(str(complete_snapshot), timeout_sec=12)
    assert outcome.value.category == "worker_exit"


def test_ready_result_does_not_extend_download_deadline(
    complete_snapshot, no_surviving_worker, monkeypatch,
):
    monkeypatch.setenv("JARVIS_TEST_WHISPER_RESULT", "ready")
    monkeypatch.setenv("JARVIS_TEST_WHISPER_EXIT_DELAY", "3.5")
    monkeypatch.setattr(model_download, "_download_worker", _slow_clean_worker)

    with pytest.raises(model_download.ModelDownloadError) as outcome:
        model_download._run_download_worker(str(complete_snapshot), timeout_sec=2)
    assert outcome.value.category == "worker_exit"


@pytest.mark.parametrize("worker", [_report_then_stall, _report_then_abort])
def test_ready_result_is_rejected_when_worker_fails_to_exit_cleanly(
    worker, complete_snapshot, no_surviving_worker, monkeypatch,
):
    monkeypatch.setattr(model_download, "_download_worker", worker)

    with pytest.raises(model_download.ModelDownloadError) as outcome:
        model_download._run_download_worker(str(complete_snapshot), timeout_sec=2)
    assert outcome.value.category == "worker_exit"


def test_late_clean_exit_is_rejected_even_when_parent_observes_it_after_resuming(
    complete_snapshot, no_surviving_worker, monkeypatch,
):
    monkeypatch.setenv("JARVIS_TEST_WHISPER_RESULT", "ready")
    monkeypatch.setenv("JARVIS_TEST_WHISPER_EXIT_DELAY", "2.5")
    monkeypatch.setattr(model_download, "_download_worker", _slow_clean_worker)
    original_join = BaseProcess.join

    def join_after_parent_delay(process, timeout=None):
        # Simulate the parent resuming after both the deadline and the clean exit.
        return original_join(process, timeout=6)

    monkeypatch.setattr(BaseProcess, "join", join_after_parent_delay)

    with pytest.raises(model_download.ModelDownloadError) as outcome:
        model_download._run_download_worker(str(complete_snapshot), timeout_sec=2)
    assert outcome.value.category == "worker_exit"
