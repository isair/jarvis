"""Microphone level sharing and the PTT energy-core input."""
from __future__ import annotations

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from jarvis import mic_level


def _wait_level(path, expected, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = mic_level.read_mic_level(max_age_s=1.0, path=path)
        if value is not None and abs(value - expected) < 1e-4:
            return value
        time.sleep(0.01)
    raise AssertionError(f"mic level {expected} not visible in {path}")


def _isolated(monkeypatch, tmp_path):
    path = tmp_path / "mic_level"
    monkeypatch.setattr(mic_level, "MIC_LEVEL_PATH", path)
    mic_level.update_mic_level(0.0)
    _wait_level(path, 0.0)
    return path


def test_update_reads_and_clamps(monkeypatch, tmp_path):
    path = _isolated(monkeypatch, tmp_path)
    mic_level.update_mic_level(0.25)
    _wait_level(path, 0.25)
    mic_level.update_mic_level(2.0)
    _wait_level(path, 1.0)
    mic_level.update_mic_level(-1.0)
    _wait_level(path, 0.0)


def test_missing_or_stale_level_is_none(tmp_path):
    missing = tmp_path / "missing"
    assert mic_level.read_mic_level(1.0, path=missing) is None

    stale = tmp_path / "stale"
    stale.write_text("0.5\n")
    os.utime(stale, (0, 0))
    assert mic_level.read_mic_level(1.0, path=stale) is None

    fresh = tmp_path / "fresh"
    fresh.write_text("0.42\n")
    os.utime(fresh, (time.time(), time.time()))
    assert mic_level.read_mic_level(1.0, path=fresh) == pytest.approx(0.42)


def test_ptt_audio_callback_updates_and_resets_level(monkeypatch, tmp_path):
    from jarvis.listening.ptt_engine import PushToTalkEngine

    path = _isolated(monkeypatch, tmp_path)
    cfg = SimpleNamespace(
        voice_device=None,
        sample_rate=16000,
        voice_control_mode="push_to_talk",
        ptt_activation_sound_s=0.16,
        ptt_deactivation_sound_s=0.14,
    )
    engine = PushToTalkEngine(
        cfg, stt_manager=None, voice_thread=None,
        emit=lambda *args, **kwargs: None,
    )

    engine._audio_callback(np.zeros((480, 1), dtype=np.float32), 480, None, None)
    _wait_level(path, 0.0)

    engine._audio_callback(np.full((480, 1), 0.5, dtype=np.float32), 480, None, None)
    _wait_level(path, 1.0)  # 0.5 RMS / 0.05 reference, clamped

    engine._stop_stream()
    _wait_level(path, 0.0)