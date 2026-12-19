"""Speech output availability reflects whether the local model can load."""
import sys

import pytest

import jarvis.output.tts as speech

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('backend', ['piper', 'chatterbox'])
@pytest.mark.parametrize('entrypoint', ['start', 'speak'])
def test_failed_model_load_disables_runtime_speech_output(monkeypatch, tmp_path, backend, entrypoint, capsys):
    if backend == 'piper':
        engine = speech.PiperTTS(model_path=str(tmp_path / 'missing-voice.onnx'))
        monkeypatch.setattr(speech, '_download_piper_voice', lambda *args, **kwargs: None)
    else:
        engine = speech.ChatterboxTTS()
        monkeypatch.setitem(sys.modules, 'torch', None)
    try:
        if entrypoint == 'start':
            engine.start()
        else:
            engine.speak('A reply that cannot be synthesised')
        assert not engine.enabled
        assert not engine.is_speaking()
        engine.speak('A reply that cannot be synthesised')
        output = capsys.readouterr()
        assert 'unavailable' in (output.out + output.err).lower()
    finally:
        engine.stop()


def test_daemon_reports_failed_speech_output_without_a_success_message(monkeypatch, tmp_path, capsys):
    from jarvis import daemon
    engine = speech.PiperTTS(model_path=str(tmp_path / 'missing-voice.onnx'))
    monkeypatch.setattr(speech, '_download_piper_voice', lambda *args, **kwargs: None)
    try:
        daemon._start_tts_engine(engine)
        output = capsys.readouterr().out
        assert 'speech output unavailable' in output.lower()
        assert 'TTS engine started' not in output
    finally:
        engine.stop()


@pytest.mark.parametrize('backend', ['piper', 'chatterbox'])
def test_available_backend_starts_and_delivers_speech(monkeypatch, backend, capsys):
    import threading
    from jarvis import daemon
    engine = speech.PiperTTS() if backend == 'piper' else speech.ChatterboxTTS()
    loader = '_ensure_initialized' if backend == 'piper' else '_ensure_model'
    monkeypatch.setattr(engine, loader, lambda: True)
    delivered = []
    done = threading.Event()
    def synthesise(request):
        delivered.append(request.text)
        done.set()
    monkeypatch.setattr(engine, '_speak_once', synthesise)
    try:
        daemon._start_tts_engine(engine)
        engine.speak('Test reply')
        assert done.wait(timeout=1)
        assert delivered == ['Test reply']
        assert 'TTS engine started' in capsys.readouterr().out
    finally:
        engine.stop()


def test_configured_disabled_speech_output_is_reported_without_model_loading(monkeypatch, capsys):
    from jarvis import daemon
    engine = speech.PiperTTS(enabled=False)
    monkeypatch.setattr(engine, '_ensure_initialized', lambda: pytest.fail('unexpected model load'))
    daemon._start_tts_engine(engine)
    assert 'TTS disabled' in capsys.readouterr().out


@pytest.mark.parametrize('backend', ['piper', 'chatterbox'])
@pytest.mark.usefixtures('no_network')
def test_voice_loader_failure_logs_reason_without_private_paths(
    monkeypatch, tmp_path, backend, capsys, recwarn,
):
    from types import ModuleType, SimpleNamespace

    monkeypatch.setenv('JARVIS_VOICE_DEBUG', '1')
    voice_path = tmp_path / 'private-synthetic-voice.onnx'

    def fail_load(*args, **kwargs):
        raise PermissionError(13, 'access denied to a synthetic model', str(voice_path))

    module_name, loader_name, factory_name = (
        ('piper', 'PiperVoice', 'load') if backend == 'piper'
        else ('chatterbox', 'ChatterboxTTS', 'from_pretrained')
    )
    package = ModuleType(module_name)
    package.__path__ = []
    loader = SimpleNamespace(**{factory_name: fail_load})
    module = SimpleNamespace(**{loader_name: loader})
    monkeypatch.setitem(sys.modules, module_name, package)
    monkeypatch.setitem(sys.modules, f'{module_name}.{"voice" if backend == "piper" else "tts"}', module)
    if backend == 'piper':
        voice_path.write_bytes(b'owned placeholder')
        voice_path.with_suffix('.onnx.json').write_text('{}')
        engine = speech.PiperTTS(model_path=str(voice_path))
    else:
        monkeypatch.setitem(sys.modules, 'torch', ModuleType('torch'))
        monkeypatch.setitem(sys.modules, 'torchaudio', ModuleType('torchaudio'))
        engine = speech.ChatterboxTTS(device='cpu')

    try:
        engine.start()
        captured = capsys.readouterr()
        messages = '\n'.join([captured.out, captured.err, *(str(item.message) for item in recwarn)])
        assert not engine.enabled
        assert 'speech output unavailable' in messages
        assert 'PermissionError' in messages
        assert 'private-synthetic-voice' not in messages
        assert str(tmp_path) not in messages
    finally:
        engine.stop()


@pytest.mark.parametrize('failure', ['read_timeout', 'http_error'])
@pytest.mark.usefixtures('no_network')
def test_voice_download_failure_logs_reason_without_request_details(
    monkeypatch, tmp_path, failure, capsys,
):
    from types import SimpleNamespace
    import requests

    monkeypatch.setenv('JARVIS_VOICE_DEBUG', '1')
    monkeypatch.setattr(speech, '_get_piper_models_dir', lambda: tmp_path)

    def get(*args, **kwargs):
        detail = 'synthetic request detail from https://example.invalid/private-request'
        if failure == 'read_timeout':
            raise requests.exceptions.ReadTimeout(detail)
        response = requests.Response()
        response.status_code = 404
        raise requests.exceptions.HTTPError(detail, response=response)

    monkeypatch.setattr(requests, 'get', get)
    monkeypatch.setattr(speech, 'time', SimpleNamespace(sleep=lambda _: None))
    engine = speech.PiperTTS(model_path=str(tmp_path / 'en_GB-private-voice.onnx'))
    try:
        engine.start()
        captured = capsys.readouterr()
        messages = captured.out + captured.err
        assert not engine.enabled
        assert 'speech output unavailable' in messages
        assert ('ReadTimeout' if failure == 'read_timeout' else 'HTTP 404') in messages
        assert 'example.invalid' not in messages
        assert 'en_GB-private-voice' not in messages
    finally:
        engine.stop()
