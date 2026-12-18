"""Stopping during MLX preparation prevents later startup work."""

import time
from threading import Event
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures('no_network')]


@pytest.mark.parametrize('phase', [
    'snapshot_admission', 'snapshot', 'warmup_input', 'warmup', 'rate_limit',
    'retry_notice', 'ready_notice', 'input_notice',
])
def test_mlx_startup_honours_stop_before_next_stage(tmp_path, monkeypatch, capsys, phase):
    import huggingface_hub
    import numpy
    from jarvis.listening import listener as voice
    from jarvis.listening import model_download
    from test_voice_listener import _create_mock_config

    waiting = Event()
    release = Event()
    downloads, warmups, retries, audio_attempts = [], [], [], []
    probe_joins = []

    def wait_for_stop():
        waiting.set()
        assert release.wait(5), 'The owned fixture did not release model work'

    def snapshot_download(**kwargs):
        downloads.append(kwargs['repo_id'])
        if len(downloads) == 1 and phase in ('snapshot', 'rate_limit'):
            wait_for_stop()
        if len(downloads) == 1 and phase in ('rate_limit', 'retry_notice'):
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

    if phase == 'snapshot_admission':
        def announce_start(message, **kwargs):
            if message.startswith('📥 Checking Whisper model files'):
                wait_for_stop()
            print(message, **kwargs)

        monkeypatch.setattr(model_download, 'print', announce_start, raising=False)

    if phase in ('retry_notice', 'ready_notice', 'input_notice'):
        def announce_listener(message, **kwargs):
            print(message, **kwargs)
            if ((phase == 'retry_notice' and 'retrying in' in message)
                    or (phase == 'ready_notice' and 'ready (Apple Silicon GPU)' in message)
                    or (phase == 'input_notice' and 'Using audio device:' in message)):
                wait_for_stop()

        monkeypatch.setattr(voice, 'print', announce_listener, raising=False)

    listener_numpy = SimpleNamespace(**vars(numpy))
    if phase == 'warmup_input':
        def standard_normal(size):
            wait_for_stop()
            return numpy.zeros(size)

        listener_numpy.random = SimpleNamespace(
            default_rng=lambda seed: SimpleNamespace(standard_normal=standard_normal),
        )

    monkeypatch.setattr(huggingface_hub, 'snapshot_download', snapshot_download)
    monkeypatch.setattr(voice, 'sys', SimpleNamespace(platform='linux'))
    monkeypatch.setattr(voice, 'np', listener_numpy)
    device = {'name': 'Owned input', 'max_input_channels': 1}
    monkeypatch.setattr(voice, 'sd', SimpleNamespace(
        query_devices=lambda index=None: [device] if index is None else device,
    ))
    monkeypatch.setattr(voice, 'input_device_label', lambda *_: device['name'])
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
    probes = []
    if phase == 'ready_notice':
        probes.append(SimpleNamespace(
            join=lambda *, timeout: probe_joins.append(timeout),
            is_alive=lambda: False,
        ))
    monkeypatch.setattr(owner, '_start_llm_warmup', lambda: probes)
    monkeypatch.setattr(owner, '_report_llm_warmup', lambda: None)
    owner.start()
    try:
        assert waiting.wait(3), 'The startup fixture did not reach the requested stage'
        owner.stop()
        release.set()
        owner.join(3)
        assert not owner.is_alive()
        expected_downloads = 0 if phase == 'snapshot_admission' else 1
        assert len(downloads) == expected_downloads, 'Stopped listener started or retried the download'
        assert not retries
        entered_warmup = phase in ('warmup', 'ready_notice', 'input_notice')
        assert warmups == ([str(tmp_path)] if entered_warmup else [])
        assert not audio_attempts, 'Stopped listener tried to open audio'
        assert not probe_joins, 'Stopped listener began waiting for a model probe'
        output = capsys.readouterr().out
        assert ('ready (Apple Silicon GPU)' in output) == (phase in ('ready_notice', 'input_notice'))
        assert 'Listening!' not in output
        assert 'Failed to initialise MLX Whisper' not in output
        if phase in ('snapshot_admission', 'snapshot', 'rate_limit', 'retry_notice'):
            assert 'Loading Whisper into memory' not in output
    finally:
        release.set()
        owner.stop()
        owner.join(5)
        assert not owner.is_alive()
