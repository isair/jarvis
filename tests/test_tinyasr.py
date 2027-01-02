"""Offline behaviour of the opt-in speech backend."""

from types import SimpleNamespace

import pytest

from jarvis import config
from jarvis.listening.listener import VoiceListener

pytestmark = pytest.mark.unit


def test_backend_choice(monkeypatch, tmp_path):
    monkeypatch.delenv("JARVIS_WHISPER_BACKEND", raising=False)
    path = tmp_path / "config.json"
    path.write_text('{"whisper_backend": "tinyasr"}')
    monkeypatch.setattr(config, "get_config_path", lambda: path)
    assert config.load_settings().whisper_backend == "tinyasr"
    assert config.get_default_config()["whisper_backend"] == "auto"
    assert config.get_default_config()["whisper_model"] == "medium"


def test_spoken_active_labels_only():
    from jarvis.listening.tinyasr import spoken_labels

    assert spoken_labels(
        "Coffee, CAFÉ and tea time?", ["Tea", "fee", "cafe\u0301", "TEA"]
    ) == ("Tea", "café")
    assert spoken_labels("Tea " + "x" * 170, ["Tea"]) == ()


def test_selective_vocabulary():
    from jarvis.listening.tinyasr import vocabulary

    assert vocabulary(("Tea",), b"en", 16000, 4) == b"Tea"
    for args in [(b"ru", 16000, 4), (b"en", 15999, 4), (b"en", 16000, 1)]:
        assert vocabulary(("Tea",), *args) is None


def test_listener_transcription():
    import threading

    listener = SimpleNamespace(
        _whisper_backend="tinyasr",
        transcribe_lock=threading.Lock(),
        model=SimpleNamespace(transcribe=lambda audio, labels: ("hello", "en")),
    )
    assert VoiceListener._transcribe_audio(listener, []) == ("hello", "en", ())


def test_completed_follow_up_and_stale_context(monkeypatch):
    import threading
    from dataclasses import replace

    from jarvis.listening import tinyasr
    from jarvis.listening.listener import _TranscriptionJob

    monkeypatch.setattr(tinyasr, "active_labels", lambda: ("Green Tea", "Supper"))
    listener = VoiceListener.__new__(VoiceListener)
    listener._completed_playback_start = 1
    listener._capture_generation = 1
    listener._whisper_backend = "tinyasr"
    listener.transcribe_lock = threading.Lock()
    listener.model = SimpleNamespace(
        transcribe=lambda audio, labels: (" ".join(labels), "en")
    )
    listener.echo_detector = SimpleNamespace(
        _tts_start_time=1,
        _last_tts_finish_time=2,
        _last_tts_text="Do you mean green tea?",
    )
    listener.tts = SimpleNamespace(is_speaking=lambda: False)
    listener.state_manager = SimpleNamespace(
        was_speech_during_hot_window=lambda start, end: start < 6
    )
    job = _TranscriptionJob([], 3, 5, 0.3, 1, False, 1)
    assert listener._transcribe_audio([], job=job)[0] == "Green Tea"
    for changes in [
        {"capture_generation": 2},
        {"captured_during_tts": True},
        {"captured_tts_start_time": 0.5},
        {"start_time": 7, "end_time": 9},
    ]:
        assert not listener._transcribe_audio([], job=replace(job, **changes))[0]
    monkeypatch.setattr(tinyasr, "active_labels", lambda: ())
    assert not listener._transcribe_audio([], job=job)[0]


def test_dictation_has_no_timer_vocabulary():
    import threading

    from jarvis.dictation.dictation_engine import DictationEngine

    model = SimpleNamespace(
        transcribe=lambda audio, labels=(): ("private" if labels else "notes", "en")
    )
    engine = SimpleNamespace(
        _transcribe_lock=threading.Lock(),
        _whisper_backend_ref=lambda: "tinyasr",
        _whisper_model_ref=lambda: model,
    )
    assert DictationEngine._transcribe(engine, []) == "notes"


def test_missing_runtime_preserves_whisper_choice(monkeypatch, tmp_path):
    from pathlib import Path

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    listener = VoiceListener.__new__(VoiceListener)
    listener.cfg = SimpleNamespace(
        whisper_backend="tinyasr", wake_word="test", whisper_model="small"
    )
    listener._load_speech_backend()
    assert listener._whisper_backend in ("mlx", "faster-whisper")
    assert listener.cfg.whisper_backend == "tinyasr"
    assert listener.cfg.whisper_model == "small"


def test_installed_backend_serves_speech_and_preserves_language(monkeypatch):
    import threading

    from jarvis.listening import tinyasr

    class LocalBackend:
        def __init__(self, wake):
            self.wake = wake

        def transcribe(self, audio, labels):
            return self.wake, "uk"

    monkeypatch.setattr(tinyasr, "TinyASR", LocalBackend)
    listener = VoiceListener.__new__(VoiceListener)
    listener.transcribe_lock = threading.Lock()
    listener.cfg = SimpleNamespace(whisper_backend="tinyasr", wake_word="Тест")
    listener._load_speech_backend()
    assert listener._transcribe_audio([]) == ("Тест", "uk", ())


@pytest.mark.parametrize(
    ("candidates", "expected"),
    [
        ([("Yes", 0.2), ("yes.", 1.0), ("yes", 2.0)], "Yes"),
        ([("Yes", 0.2), ("yet", 1.0), ("yes", 1.0)], ""),
        ([("yes", 2.0), ("yes", 1.0), ("yes", 2.0)], ""),
        ([("yes", 0.2)], ""),
    ],
)
def test_short_recovery_requires_stable_acoustic_support(candidates, expected):
    from jarvis.listening.tinyasr import _Decoder

    decoder = SimpleNamespace(_candidates=lambda audio: candidates)
    assert _Decoder._short_reply(decoder, []) == expected


def test_context_is_bounded_and_cannot_match_a_partial_word():
    from jarvis.listening.tinyasr import spoken_labels

    assert spoken_labels("bread rice soup tea", ["bread", "rice", "soup", "tea"]) == (
        "bread",
        "rice",
        "soup",
    )
    assert not spoken_labels("coff" + "ee " + "x" * 157, ["ee"])


def test_routing_assets_match_decoder_dimensions():
    from pathlib import Path

    import numpy as np

    from jarvis.listening.tinyasr import load_weights

    assets = Path(__file__).resolve().parents[1] / "scripts" / "tinyasr"
    for name, features in (
        ("general", 512 * 5),
        ("prefix", 512 * 5),
        ("spectral", 24 * 17),
    ):
        weights = load_weights(assets, name, features)
        assert weights.shape == (features + 1,)
        assert np.isfinite(weights).all()


@pytest.mark.parametrize("data", ["[0]", "[1, NaN]", "[[1, 0]]"])
def test_unusable_routing_weights_are_rejected(tmp_path, data):
    from jarvis.listening.tinyasr import load_weights

    (tmp_path / "spectral.json").write_text(data)
    with pytest.raises(ValueError):
        load_weights(tmp_path, "spectral", 1)


def test_only_unreferenced_decoders_release_native_handles_at_shutdown(tmp_path):
    """A daemon worker can retain a decoder through interpreter shutdown."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    probe = """
import gc
import gzip
from pathlib import Path
from unittest.mock import Mock
from jarvis.listening.tinyasr import _Decoder

for name in ("en-fa.tzf", "silero_vad.onnx", "tinylid.bin"):
    Path(name + ".gz").write_bytes(gzip.compress(b"fixture"))

def decoder(tag):
    lib = Mock()
    lib.tinyasr_load.return_value = tag + "-model"
    lib.tinylid_load.return_value = tag + "-lid"
    lib.tinylid_set_vad.return_value = 0
    lib.tinyasr_free.side_effect = print
    lib.tinylid_free.side_effect = print
    return _Decoder(lib, Path.cwd(), b"test", auto=False)

retained = decoder("active")
other = decoder("released")
del other
gc.collect()
"""
    env = dict(os.environ, PYTHONPATH=str(Path(config.__file__).resolve().parents[1]))
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert sorted(result.stdout.splitlines()) == ["released-lid", "released-model"]
