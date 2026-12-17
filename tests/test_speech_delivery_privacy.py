"""Speech failures end the request without disclosing its data."""

import sys
import tempfile
from pathlib import Path

import pytest

from jarvis.output import tts as speech

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures('no_network')]


@pytest.mark.parametrize('backend', [speech.PiperTTS, speech.ChatterboxTTS])
@pytest.mark.parametrize('phase', ['synthesis', 'playback'])
def test_backend_error_keeps_reply_and_audio_path_private(
    backend, phase, make_speech_backend, tmp_path, monkeypatch, capsys, recwarn,
):
    engine = make_speech_backend(backend)
    private_reply = 'synthetic private reply'
    audio_path = tmp_path / 'synthetic-private-audio.wav'
    monkeypatch.setenv('JARVIS_VOICE_DEBUG', '1')

    def fail_with_details(*args, **kwargs):
        raise RuntimeError(f'Owned failure for {private_reply} at {audio_path}')

    if phase == 'synthesis':
        target, method = ((engine._voice, 'synthesize') if backend is speech.PiperTTS
                          else (engine._model, 'generate'))
    elif backend is speech.PiperTTS:
        target, method = sys.modules['sounddevice'], 'OutputStream'
    else:
        target, method = sys.modules['pygame'].mixer.music, 'load'
    monkeypatch.setattr(target, method, fail_with_details)

    terminals, successes = [], []
    engine.speak(private_reply, completion_callback=lambda: successes.append(True),
                 terminal_callback=terminals.append)
    engine._run()

    assert terminals == ['failed']
    assert not successes
    captured = capsys.readouterr()
    messages = '\n'.join([captured.out, captured.err, *(str(item.message) for item in recwarn)])
    assert private_reply not in messages
    assert str(audio_path) not in messages
    assert f'{phase} failed (RuntimeError)' in messages


def test_worker_error_keeps_reply_private(
    make_speech_backend, monkeypatch, capsys,
):
    engine = make_speech_backend(speech.PiperTTS)
    private_reply = 'synthetic private worker reply'
    monkeypatch.setenv('JARVIS_VOICE_DEBUG', '1')

    def fail(request):
        raise ValueError(request.text)

    monkeypatch.setattr(engine, '_speak_once', fail)
    terminals = []
    engine.speak(private_reply, terminal_callback=terminals.append)
    engine._run()

    assert terminals == ['failed']
    output = capsys.readouterr().err
    assert private_reply not in output
    assert 'Speech worker failed (ValueError)' in output


def test_chatterbox_mixer_shutdown_error_still_removes_owned_audio(
    make_speech_backend, tmp_path, monkeypatch,
):
    engine = make_speech_backend(speech.ChatterboxTTS)
    scratch = tmp_path / 'speech-work'
    scratch.mkdir()
    monkeypatch.setattr(tempfile, 'tempdir', str(scratch))
    generated, terminals = [], []

    def save_audio(path, samples, sample_rate):
        target = Path(path)
        target.write_bytes(b'synthetic audio fixture')
        generated.append(target)

    def fail_quit():
        raise RuntimeError('Owned mixer shutdown failure')

    monkeypatch.setattr(sys.modules['torchaudio'], 'save', save_audio)
    monkeypatch.setattr(sys.modules['pygame'].mixer, 'quit', fail_quit)
    engine.speak('owned reply', terminal_callback=lambda outcome: terminals.append(
        (outcome, [path.exists() for path in generated]),
    ))
    engine._run()

    assert len(generated) == 1
    assert terminals == [('failed', [False])]
    assert not list(scratch.iterdir())
