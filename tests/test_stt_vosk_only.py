"""Vosk must own all speech recognition unless Whisper is selected explicitly."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from jarvis.listening.stt_manager import STTManager, STTUnavailableError


class FakeVosk:
    def __init__(self, text="hallo welt", fail=False, connected=True):
        self.text = text
        self.fail = fail
        self.connected = connected
        self.calls = []
        self._last_error = "connection refused" if fail else None
        self._disabled_until = 0.0

    def transcribe(self, audio, sample_rate=16000):
        self.calls.append((audio, sample_rate))
        if self.fail:
            return None
        return self.text

    def check_connection(self, timeout=None):
        return self.connected


@pytest.fixture(autouse=True)
def reset_manager():
    STTManager.reset()
    yield
    STTManager.reset()


def _cfg(**overrides):
    values = {
        "stt_engine": "vosk",
        "sample_rate": 16000,
        "vosk_fallback_to_whisper": False,
    }
    values.update(overrides)
    return type("Cfg", (), values)()


def _manager(**overrides):
    return STTManager(_cfg(**overrides))


def test_ptt_transcribe_uses_vosk_and_never_loads_whisper():
    manager = _manager()
    vosk = FakeVosk("hallo welt")
    manager.register_vosk(vosk)

    audio = np.zeros(1600, dtype=np.float32)
    assert manager.transcribe_ptt(audio) == "hallo welt"
    assert len(vosk.calls) == 1
    assert vosk.calls[0][1] == 16000
    assert manager._whisper_model is None


def test_ptt_vosk_failure_raises_without_whisper_fallback(monkeypatch):
    manager = _manager()
    manager.register_vosk(FakeVosk(fail=True))

    def forbidden(*args, **kwargs):
        raise AssertionError("Whisper must not be loaded for explicit Vosk")

    monkeypatch.setattr(manager, "get_whisper", forbidden)
    with pytest.raises(STTUnavailableError, match="Vosk"):
        manager.transcribe_ptt(np.zeros(1600, dtype=np.float32))
    assert manager._whisper_model is None


def test_ptt_auto_uses_vosk_only_even_with_fallback_setting(monkeypatch):
    manager = _manager(stt_engine="auto", vosk_fallback_to_whisper=True)
    manager.register_vosk(FakeVosk(fail=True))

    def forbidden(*args, **kwargs):
        raise AssertionError("Whisper must not be loaded for Vosk/auto")

    monkeypatch.setattr(manager, "get_whisper", forbidden)
    with pytest.raises(STTUnavailableError, match="Vosk"):
        manager.transcribe_ptt(np.zeros(1600, dtype=np.float32))
    assert manager._whisper_model is None


def test_ptt_explicit_whisper_uses_whisper():
    manager = _manager(stt_engine="whisper")

    class Model:
        def transcribe(self, audio, **kwargs):
            return [SimpleNamespace(text="whisper text")], None

    manager._whisper_model = Model()
    manager._whisper_backend = "faster-whisper"
    manager._whisper_owner = "manager"
    assert manager.transcribe_ptt(np.zeros(1600, dtype=np.float32)) == "whisper text"
    assert manager._vosk is None


def test_get_whisper_is_blocked_for_explicit_vosk():
    manager = _manager()
    with pytest.raises(RuntimeError, match="Whisper is disabled"):
        manager.get_whisper()
    assert manager._whisper_model is None


def test_status_reports_vosk_disconnected_without_whisper():
    manager = _manager()
    manager.register_vosk(FakeVosk(fail=True, connected=False))
    status = manager.status()
    assert status["vosk_connected"] is False
    assert status["vosk_error"] == "connection refused"
    assert status["whisper_loaded"] is False
    assert status["active_engine"] == "vosk"


def test_status_reports_vosk_connected_and_no_whisper():
    manager = _manager()
    manager.register_vosk(FakeVosk("ok", connected=True))
    status = manager.status()
    assert status["vosk_connected"] is True
    assert status["vosk_error"] is None
    assert status["whisper_loaded"] is False


def test_status_auto_with_vosk_down_reports_vosk_not_whisper():
    manager = _manager(stt_engine="auto")
    manager.register_vosk(FakeVosk(fail=True, connected=False))
    status = manager.status()
    assert status["active_engine"] == "vosk"
    assert status["vosk_connected"] is False
    assert status["vosk_error"] == "connection refused"
    assert status["whisper_loaded"] is False


def test_ptt_engine_uses_vosk_for_push_to_talk(qapp, monkeypatch):
    import jarvis.daemon as daemon_module
    from jarvis.listening.ptt_engine import PTTState, PushToTalkEngine

    manager = _manager()
    vosk = FakeVosk("hallo welt")
    manager.register_vosk(vosk)
    submitted = []

    def fake_submit(text, **kwargs):
        submitted.append(text)
        complete = kwargs.get("on_complete")
        if complete is not None:
            complete("answer")

    monkeypatch.setattr(daemon_module, "submit_text_query", fake_submit)
    cfg = SimpleNamespace(
        stt_engine="vosk",
        sample_rate=16000,
        voice_control_mode="push_to_talk",
    )
    engine = PushToTalkEngine(cfg, manager, voice_thread=None,
                             emit=lambda kind, data: None)
    engine._start_recording = lambda: engine._set_state(PTTState.RECORDING)

    engine.press()
    engine.confirm("activation")
    engine._chunks = [np.zeros(2000, dtype=np.float32)]
    engine.release()
    engine.confirm("deactivation")

    deadline = time.monotonic() + 2.0
    while engine.state != PTTState.IDLE and time.monotonic() < deadline:
        time.sleep(0.01)
    assert engine.state == PTTState.IDLE
    assert submitted == ["hallo welt"]
    assert len(vosk.calls) == 1
    assert manager._whisper_model is None


def test_ptt_engine_reports_vosk_failure_without_whisper(qapp, monkeypatch):
    import jarvis.daemon as daemon_module
    from jarvis.listening.ptt_engine import PTTState, PushToTalkEngine

    manager = _manager()
    manager.register_vosk(FakeVosk(fail=True))
    submitted = []
    errors = []

    def fake_submit(text, **kwargs):
        submitted.append(text)

    monkeypatch.setattr(daemon_module, "submit_text_query", fake_submit)
    cfg = SimpleNamespace(
        stt_engine="vosk",
        sample_rate=16000,
        voice_control_mode="push_to_talk",
    )
    engine = PushToTalkEngine(
        cfg, manager, voice_thread=None,
        emit=lambda kind, data: errors.append((kind, data)),
    )
    engine._start_recording = lambda: engine._set_state(PTTState.RECORDING)

    engine.press()
    engine.confirm("activation")
    engine._chunks = [np.zeros(2000, dtype=np.float32)]
    engine.release()
    engine.confirm("deactivation")

    deadline = time.monotonic() + 2.0
    while engine.state != PTTState.IDLE and time.monotonic() < deadline:
        time.sleep(0.01)
    assert engine.state == PTTState.IDLE
    assert submitted == []
    assert any(kind == "error" and "Vosk" in str(data.get("message", ""))
               for kind, data in errors)
    assert manager._whisper_model is None
