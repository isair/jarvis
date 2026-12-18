"""Voice shutdown cancels isolated faster-whisper download work."""
import os
import time
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit


def held_download(connection, model_name):
    root = Path(os.environ['JARVIS_OWNED_DOWNLOAD_CASE'])
    reported = os.environ['JARVIS_OWNED_DOWNLOAD_REPORT'] == '1'
    if reported:
        connection.send(('error', 'network', 'Owned child result'))
    pending_pid = root / 'spawned.tmp'
    pending_pid.write_text(str(os.getpid()), encoding='ascii')
    pending_pid.replace(root / 'spawned')
    deadline = time.monotonic() + 12
    while not (root / 'release').exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    if not reported:
        connection.send(('error', 'network', 'Owned fixture released'))
    connection.close()


@pytest.mark.parametrize('phase', ('startup', 'reported_result', 'warmup_recovery', 'cpu_recovery'))
def test_listener_stops_while_owned_whisper_download_is_active(
        monkeypatch, tmp_path, no_network, capsys, phase):
    import multiprocessing
    import numpy
    import psutil
    import faster_whisper.utils
    from jarvis.listening import listener as voice
    from jarvis.listening import model_download
    from test_voice_listener import _create_mock_config

    partial = tmp_path / 'model'
    partial.mkdir()
    (partial / 'download.incomplete').write_bytes(b'owned model bytes')
    monkeypatch.setenv('JARVIS_OWNED_DOWNLOAD_CASE', str(tmp_path))
    monkeypatch.setenv('JARVIS_OWNED_DOWNLOAD_REPORT', str(int(phase == 'reported_result')))
    ready = tmp_path / 'ready'
    ready.mkdir()
    for name in ('model.bin', 'config.json', 'tokenizer.json', 'vocabulary.txt'):
        (ready / name).write_bytes(b'owned fixture')

    def fail_cuda(*args, **kwargs):
        raise RuntimeError('Owned CUDA failure')

    def cached_model(*args, **kwargs):
        return str(ready if phase == 'warmup_recovery' and not models else partial)

    def load_model(*args, **kwargs):
        if phase == 'warmup_recovery' and kwargs['device'] == 'cuda' and not models:
            model = SimpleNamespace(transcribe=fail_cuda)
            models.append(model)
            return model
        pytest.fail('unexpected model load')

    models = []
    monkeypatch.setattr(faster_whisper.utils, 'download_model', cached_model)
    monkeypatch.setattr(model_download, '_download_worker', held_download)
    monkeypatch.setattr(voice, 'sys', SimpleNamespace(platform='linux'))
    monkeypatch.setattr(voice, 'np', numpy)
    monkeypatch.setattr(voice, 'sd', SimpleNamespace(query_devices=lambda: [
        {'name': 'Owned mic', 'max_input_channels': 1},
    ]))
    monkeypatch.setattr(voice, 'resolve_input_device', lambda *a, **k: {'device': 0})
    monkeypatch.setattr(voice, 'create_intent_judge', lambda cfg: None)
    monkeypatch.setattr(voice, 'FASTER_WHISPER_AVAILABLE', True)
    monkeypatch.setattr(voice, 'WhisperModel', load_model)
    audio_attempts = []

    def reject_audio(*args, **kwargs):
        audio_attempts.append(True)
        raise RuntimeError('Owned fixture cannot open audio')

    monkeypatch.setattr(voice, 'open_input_stream', reject_audio)

    device = 'cuda' if phase == 'warmup_recovery' else 'cpu'
    cfg = _create_mock_config(whisper_device=device, whisper_backend='faster-whisper')
    instance = voice.VoiceListener(None, cfg, None, None)
    monkeypatch.setattr(instance, '_start_llm_warmup', lambda: [])
    before = {child.pid for child in multiprocessing.active_children()}
    transcript = []
    if phase != 'cpu_recovery':
        thread = instance
    else:
        instance.model = SimpleNamespace(transcribe=fail_cuda)
        instance._whisper_backend = 'faster-whisper'
        instance._whisper_device = 'cuda'
        thread = Thread(target=lambda: transcript.append(instance._transcribe_audio(numpy.zeros(1600))),
                        daemon=True)
    thread.start()
    child = None
    try:
        deadline = time.monotonic() + 6
        while not (tmp_path / 'spawned').exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (tmp_path / 'spawned').exists()
        pid = int((tmp_path / 'spawned').read_text(encoding='ascii'))
        assert pid not in before
        child = psutil.Process(pid)
        assert child.ppid() == os.getpid()
        instance.stop()
        thread.join(2)
        assert not thread.is_alive(), 'The listener still waits for its live download'
        assert not child.is_running(), 'The listener returned before reaping its child'
        assert (partial / 'download.incomplete').read_bytes() == b'owned model bytes'
        assert not audio_attempts, 'Cancelled warmup continued to audio setup'
        output = capsys.readouterr().out
        assert 'Listening!' not in output
        assert 'Failed to load Whisper model' not in output
        if phase == 'cpu_recovery':
            assert transcript == [('', None, ())]
    finally:
        (tmp_path / 'release').touch()
        instance.stop()
        thread.join(6)
        assert not thread.is_alive()
        if child is not None:
            assert not child.is_running()


def test_stop_takes_priority_over_worker_failure_report(monkeypatch, no_network, capsys):
    from threading import Event

    import faster_whisper.utils

    from jarvis.listening import model_download

    stopped = Event()

    def missing_cache(*args, **kwargs):
        raise FileNotFoundError("Owned fixture has no cached model")

    def fail_after_stop(model_name, *, stop_requested):
        stopped.set()
        raise model_download.ModelDownloadError("network", "Owned worker failure")

    monkeypatch.setattr(faster_whisper.utils, "download_model", missing_cache)
    monkeypatch.setattr(model_download, "_run_download_worker", fail_after_stop)

    with pytest.raises(model_download.ModelDownloadCancelled):
        model_download.prepare_faster_whisper_model("small", stop_requested=stopped.is_set)

    assert "Check your connection" not in capsys.readouterr().out
