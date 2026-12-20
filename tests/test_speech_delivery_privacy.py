"""Speech failures end the request without disclosing its data."""

import builtins
import os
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
    generated, terminals, loaded = [], [], []

    def save_audio(path, samples, sample_rate):
        target = Path(path)
        target.write_bytes(b'synthetic audio fixture')
        generated.append(target)

    def fail_quit():
        raise RuntimeError('Owned mixer shutdown failure')

    def unlink_owned_audio(path, *args, **kwargs):
        if Path(path) in loaded:
            raise PermissionError('Owned WAV remains in use until the track is unloaded')
        return unlink(path, *args, **kwargs)

    mixer = sys.modules['pygame'].mixer
    unlink = os.unlink
    monkeypatch.setattr(sys.modules['torchaudio'], 'save', save_audio)
    monkeypatch.setattr(mixer, 'quit', fail_quit)
    monkeypatch.setattr(mixer.music, 'load', lambda path: loaded.append(Path(path)))
    monkeypatch.setattr(mixer.music, 'unload', loaded.clear, raising=False)
    monkeypatch.setattr(os, 'unlink', unlink_owned_audio)
    engine.speak('owned reply', terminal_callback=lambda outcome: terminals.append(
        (outcome, [path.exists() for path in generated]),
    ))
    engine._run()

    assert len(generated) == 1
    assert loaded == []
    assert terminals == [('failed', [False])]
    assert not list(scratch.iterdir())


def test_chatterbox_closes_failed_temporary_file_before_releasing_request(
    make_speech_backend, tmp_path, monkeypatch, capsys,
):
    engine = make_speech_backend(speech.ChatterboxTTS)
    scratch = tmp_path / 'speech-work'
    scratch.mkdir()
    named_file = tempfile.NamedTemporaryFile
    paths, terminals = [], []

    class FailedClose:
        def __init__(self, **kwargs):
            self.handle = named_file(dir=scratch, **kwargs)

        def __enter__(self):
            paths.append(Path(self.handle.name))
            return self.handle

        def __exit__(self, *_args):
            self.handle.close()
            raise OSError(f'Owned close error for {self.handle.name}')

    monkeypatch.setattr(tempfile, 'NamedTemporaryFile', FailedClose)
    engine.speak('owned reply', terminal_callback=lambda outcome: terminals.append(
        (outcome, [path.exists() for path in paths]),
    ))
    engine._run()

    assert len(paths) == 1
    assert terminals == [('failed', [False])]
    captured = capsys.readouterr()
    assert str(paths[0]) not in captured.out + captured.err
    assert 'playback failed (OSError)' in captured.out


def test_chatterbox_reports_primary_and_shutdown_errors_without_private_details(
    make_speech_backend, monkeypatch, capsys,
):
    engine = make_speech_backend(speech.ChatterboxTTS)
    mixer = sys.modules['pygame'].mixer

    def fail_load(_path):
        raise ValueError('Owned private decoder detail')

    def fail_quit():
        raise RuntimeError('Owned private mixer detail')

    monkeypatch.setattr(mixer.music, 'load', fail_load)
    monkeypatch.setattr(mixer, 'quit', fail_quit)
    terminals = []
    engine.speak('owned reply', terminal_callback=terminals.append)
    engine._run()

    captured = capsys.readouterr()
    messages = captured.out + captured.err
    assert terminals == ['failed']
    assert 'playback failed (ValueError)' in messages
    assert 'mixer shutdown failed (RuntimeError)' in messages
    assert 'Owned private' not in messages


def test_chatterbox_reports_a_failed_audio_deletion_without_the_path(
    make_speech_backend, monkeypatch, capsys,
):
    engine = make_speech_backend(speech.ChatterboxTTS)
    generated = []
    unlink = os.unlink
    terminals = []

    def save_audio(path, _samples, _sample_rate):
        target = Path(path)
        target.write_bytes(b'owned audio fixture')
        generated.append(target)

    def deny_owned_deletion(path, *args, **kwargs):
        if Path(path) in generated:
            raise PermissionError(f'Owned deletion denied for {path}')
        return unlink(path, *args, **kwargs)

    try:
        with monkeypatch.context() as m:
            m.setattr(sys.modules['torchaudio'], 'save', save_audio)
            m.setattr(os, 'unlink', deny_owned_deletion)
            engine.speak('owned reply', terminal_callback=lambda result: terminals.append(
                (result, [path.exists() for path in generated]),
            ))
            engine._run()
    finally:
        for path in generated:
            path.unlink(missing_ok=True)

    captured = capsys.readouterr()
    assert terminals == [('completed', [True])]
    assert 'temporary audio cleanup failed (PermissionError)' in captured.out
    assert str(generated[0]) not in captured.out + captured.err


def test_piper_reports_callback_failure_outside_the_callback_without_private_details(
    make_speech_backend, monkeypatch, capsys,
):
    engine = make_speech_backend(speech.PiperTTS)
    sd = sys.modules['sounddevice']
    terminal = []

    class BrokenOutput:
        def __setitem__(self, _index, _value):
            raise ValueError('Owned private output buffer detail')

    def start(stream):
        with pytest.raises(sd.CallbackAbort):
            stream.callback(BrokenOutput(), 1024, None, None)
        captured = capsys.readouterr()
        assert 'playback callback failed' not in captured.out + captured.err
        assert 'Owned private' not in captured.out + captured.err

    monkeypatch.setattr(sd.OutputStream, 'start', start)
    engine.speak('owned reply', terminal_callback=terminal.append)
    engine._run()

    captured = capsys.readouterr()
    assert terminal == ['failed']
    assert 'playback callback failed (ValueError)' in captured.out
    assert 'Owned private' not in captured.out + captured.err


@pytest.mark.parametrize(('backend', 'missing_module'), [
    (speech.PiperTTS, 'sounddevice'),
    (speech.ChatterboxTTS, 'pygame'),
])
def test_missing_output_dependency_is_a_playback_failure(
    backend, missing_module, make_speech_backend, monkeypatch, capsys,
):
    engine = make_speech_backend(backend)
    original_import = builtins.__import__
    synthesised = []
    target, method = ((engine._voice, 'synthesize') if backend is speech.PiperTTS
                      else (engine._model, 'generate'))
    monkeypatch.setattr(target, method, lambda *args, **kwargs: synthesised.append(True))

    def import_backend(name, *args, **kwargs):
        if name == missing_module:
            raise ImportError('Owned private output library path')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', import_backend)
    terminals = []
    engine.speak('owned reply', terminal_callback=terminals.append)
    engine._run()

    captured = capsys.readouterr()
    assert terminals == ['failed']
    assert synthesised == []
    assert 'playback failed (ImportError)' in captured.out
    assert 'Owned private' not in captured.out + captured.err
