"""Listener exit releases audible feedback and scheduled engagement."""
import sys
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from jarvis.listening import listener as voice

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures('no_network')]


@pytest.mark.parametrize('fails', [False, True])
def test_listener_exit_closes_thinking_stream_and_cancels_follow_up(monkeypatch, mock_config, fails):
    started, closed = Event(), Event()
    class Stream:
        def __init__(self, **kwargs):
            pass
        def start(self):
            started.set()
        def close(self):
            closed.set()
    monkeypatch.setitem(sys.modules, 'sounddevice', SimpleNamespace(OutputStream=Stream))
    monkeypatch.setattr(voice, 'create_intent_judge', lambda cfg: None)
    monkeypatch.setattr(voice, 'webrtcvad', None)
    mock_config.tune_enabled = True
    mock_config.echo_tolerance = 60
    instance = voice.VoiceListener(None, mock_config, None, None)
    players = []
    def listen():
        instance._start_thinking_tune()
        players.append(instance._tune_player)
        assert started.wait(2), 'Synthetic output stream did not start'
        instance.state_manager.schedule_hot_window_activation()
        assert instance.state_manager.was_speech_during_hot_window(0)
        if fails:
            raise RuntimeError('intent processing failed')
    monkeypatch.setattr(instance, '_run', listen)
    try:
        if fails:
            with pytest.raises(RuntimeError, match='intent processing failed'):
                instance.run()
        else:
            instance.run()
        assert closed.is_set(), 'Listener exited with a thinking output stream still open'
        assert not players[0].is_playing(), 'Listener exited while its thinking sound was playing'
        assert not instance.state_manager.was_speech_during_hot_window(0)
    finally:
        instance.stop()


@pytest.mark.parametrize("stop_phase", ["wait", "report", None])
def test_listener_exit_while_startup_waits_for_model_probe(
        monkeypatch, mock_config, capsys, stop_phase):
    waiting, release_probe, capture_attempted = Event(), Event(), Event()
    monkeypatch.setattr(voice, 'sys', SimpleNamespace(platform='linux'))
    monkeypatch.setattr(voice, 'sd', SimpleNamespace(
        query_devices=lambda *args: [{'name': 'Owned input', 'max_input_channels': 1}],
    ))
    monkeypatch.setattr(voice, 'resolve_input_device', lambda *args: {'device': 0})
    monkeypatch.setattr(voice, 'create_intent_judge', lambda cfg: None)
    monkeypatch.setattr(voice, 'FASTER_WHISPER_AVAILABLE', True)
    monkeypatch.setattr(voice, '_load_faster_whisper_model', lambda *args, **kwargs: object())
    mock_config.voice_device = None
    mock_config.whisper_backend = 'faster-whisper'
    mock_config.whisper_device = 'cpu'
    instance = voice.VoiceListener(None, mock_config, None, None)
    monkeypatch.setattr(instance, '_decode_faster_whisper', lambda audio: None)

    def probe():
        if release_probe.wait(10):
            instance._llm_warmup_results['chat'] = ('fixture-model', True)

    worker = Thread(target=probe, daemon=True)
    join_worker = worker.join

    def observe_probe_wait(timeout=None):
        waiting.set()
        join_worker(timeout)

    monkeypatch.setattr(worker, 'join', observe_probe_wait)

    def start_model_probes():
        instance._llm_warmup_results = {}
        worker.start()
        return [worker]

    def try_capture(*args, **kwargs):
        capture_attempted.set()
        raise RuntimeError('Owned startup fixture ends before opening an input stream')

    monkeypatch.setattr(instance, '_start_llm_warmup', start_model_probes)
    if stop_phase == "report":
        report_warmup = instance._report_llm_warmup

        def report_then_stop():
            report_warmup()
            instance.stop()

        monkeypatch.setattr(instance, "_report_llm_warmup", report_then_stop)
    monkeypatch.setattr(voice, 'open_input_stream', try_capture)
    instance.start()
    try:
        assert waiting.wait(3), 'Listener did not wait for the owned model probe'
        assert not capture_attempted.is_set()
        if stop_phase == "wait":
            instance.stop()
        else:
            release_probe.set()
        instance.join(2)

        assert not instance.is_alive(), 'Listener shutdown waited for the model probe'
        output = capsys.readouterr().out
        if stop_phase == "wait":
            assert worker.is_alive(), 'The owned model probe must still be in flight'
            assert not capture_attempted.is_set()
            assert 'warmup probe' not in output
        else:
            assert capture_attempted.is_set() == (stop_phase is None)
            assert "Model 'fixture-model': warmup probe passed" in output
    finally:
        release_probe.set()
        instance.stop()
        instance.join(3)
        if worker.ident is not None:
            join_worker(3)
        assert not instance.is_alive()
        assert not worker.is_alive()
