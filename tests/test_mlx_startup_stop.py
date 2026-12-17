"""Stopping during MLX preparation prevents later startup work."""

import time
from threading import Event
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures('no_network')]


@pytest.mark.parametrize('phase', ['snapshot', 'warmup', 'rate_limit'])
def test_mlx_startup_honours_stop_before_next_stage(tmp_path, monkeypatch, capsys, phase):
    import huggingface_hub
    import numpy
    from jarvis.listening import listener as voice
    from test_voice_listener import _create_mock_config

    waiting = Event()
    release = Event()
    downloads, warmups, retries, audio_attempts = [], [], [], []

    def wait_for_stop():
        waiting.set()
        assert release.wait(5), 'The owned fixture did not release model work'

    def snapshot_download(**kwargs):
        downloads.append(kwargs['repo_id'])
        if len(downloads) == 1 and phase in ('snapshot', 'rate_limit'):
            wait_for_stop()
            if phase == 'rate_limit':
                raise RuntimeError('429 Owned fixture reached rate limit')
        return str(tmp_path)

    def transcribe(*args, **kwargs):
        warmups.append(kwargs['path_or_hf_repo'])
        if phase == 'warmup':
            wait_for_stop()
        return {'text': ''}

    def reject_audio(*args, **kwargs):
        audio_attempts.append(True)
        raise RuntimeError('Owned fixture cannot open an audio device')

    monkeypatch.setattr(huggingface_hub, 'snapshot_download', snapshot_download)
    monkeypatch.setattr(voice, 'sys', SimpleNamespace(platform='linux'))
    monkeypatch.setattr(voice, 'np', numpy)
    monkeypatch.setattr(voice, 'sd', SimpleNamespace(query_devices=lambda: [
        {'name': 'Owned input', 'max_input_channels': 1},
    ]))
    monkeypatch.setattr(voice, 'resolve_input_device', lambda *a, **k: {'device': 0})
    monkeypatch.setattr(voice, 'create_intent_judge', lambda cfg: None)
    monkeypatch.setattr(voice, 'MLX_WHISPER_AVAILABLE', True)
    monkeypatch.setattr(voice, 'mlx_whisper', SimpleNamespace(transcribe=transcribe), raising=False)
    monkeypatch.setattr(voice, 'open_input_stream', reject_audio)
    listener_clock = SimpleNamespace(**vars(time))
    listener_clock.sleep = retries.append
    monkeypatch.setattr(voice, 'time', listener_clock)

    cfg = _create_mock_config(whisper_backend='mlx')
    owner = voice.VoiceListener(None, cfg, None, None)
    monkeypatch.setattr(owner, '_start_llm_warmup', lambda: [])
    owner.start()
    try:
        assert waiting.wait(3), 'The startup fixture did not reach the requested stage'
        owner.stop()
        release.set()
        owner.join(3)
        assert not owner.is_alive()
        assert len(downloads) == 1, 'Stopped listener retried the download'
        assert not retries
        assert warmups == ([str(tmp_path)] if phase == 'warmup' else [])
        assert not audio_attempts, 'Stopped listener tried to open audio'
        output = capsys.readouterr().out
        assert 'ready (Apple Silicon GPU)' not in output
        assert 'Failed to initialise MLX Whisper' not in output
        if phase != 'warmup':
            assert 'Loading Whisper into memory' not in output
    finally:
        release.set()
        owner.stop()
        owner.join(5)
        assert not owner.is_alive()
