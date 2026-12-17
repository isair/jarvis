"""Downloads cannot take down the listener or admit incomplete model files."""
import os
import time
from threading import Thread
from unittest.mock import MagicMock
from pathlib import Path

import pytest

from jarvis.listening import model_download

pytestmark = pytest.mark.unit


def complete_model(path):
    path.mkdir(parents=True, exist_ok=True)
    for name in ('model.bin', 'config.json', 'tokenizer.json', 'vocabulary.json'):
        (path / name).write_bytes(b'{}')
    return path


def successful_worker(connection, model_name):
    connection.send(('ready', os.environ.get('JARVIS_TEST_WHISPER_PATH', model_name), ''))
    connection.close()


def failed_worker(connection, model_name):
    connection.send(('error', 'rate_limit', 'HTTP 429'))
    connection.close()


def aborted_worker(connection, model_name):
    # A non-zero native exit has the same IPC outcome as a native abort.
    os._exit(6)


def stalled_worker(connection, model_name):
    time.sleep(30)


@pytest.mark.parametrize('missing', ['model.bin', 'config.json', 'tokenizer.json', 'vocabulary.json'])
def test_partial_cache_is_completed_by_worker_before_loading(tmp_path, monkeypatch, missing):
    partial = complete_model(tmp_path / 'partial')
    (partial / missing).unlink()
    ready = complete_model(tmp_path / 'ready')
    import faster_whisper.utils
    monkeypatch.setattr(faster_whisper.utils, 'download_model', lambda *a, **k: str(partial))
    monkeypatch.setattr(model_download, '_download_worker', successful_worker, raising=False)
    monkeypatch.setenv('JARVIS_TEST_WHISPER_PATH', str(ready))
    assert model_download.prepare_faster_whisper_model('small') == str(ready)


def test_complete_cache_loads_offline_without_starting_worker(tmp_path, monkeypatch):
    ready = complete_model(tmp_path / 'ready')
    import faster_whisper.utils
    def cached(name, **kwargs):
        assert kwargs['local_files_only']
        return str(ready)
    monkeypatch.setattr(faster_whisper.utils, 'download_model', cached)
    def unexpected_worker(*args):
        pytest.fail('Complete cached models must stay offline')
    monkeypatch.setattr(model_download, '_run_download_worker', unexpected_worker, raising=False)
    assert model_download.prepare_faster_whisper_model('small') == str(ready)


@pytest.mark.parametrize('worker,category', [(aborted_worker, 'worker_exit'),
                                            (stalled_worker, 'timeout'),
                                            (failed_worker, 'rate_limit')])
def test_child_failures_are_bounded_and_report_their_category(monkeypatch, worker, category):
    monkeypatch.setattr(model_download, '_download_worker', worker, raising=False)
    start = time.monotonic()
    with pytest.raises(model_download.ModelDownloadError) as failure:
        model_download._run_download_worker('small', timeout_sec=0.8)
    assert failure.value.category == category
    assert time.monotonic() - start < 5


def test_successful_child_cannot_supply_incomplete_model(tmp_path, monkeypatch):
    monkeypatch.setattr(model_download, '_download_worker', successful_worker, raising=False)
    with pytest.raises(model_download.ModelDownloadError) as failure:
        model_download._run_download_worker(str(tmp_path), timeout_sec=5)
    assert failure.value.category == 'incomplete'


def test_rate_limit_status_survives_wrapped_cache_error():
    from types import SimpleNamespace
    original = RuntimeError('remote request rejected')
    original.response = SimpleNamespace(status_code=429)
    wrapped = FileNotFoundError('cache unavailable')
    wrapped.__cause__ = original
    assert model_download._download_error_category(wrapped) == 'rate_limit'


def listener_for_loading(monkeypatch):
    from unittest.mock import MagicMock
    from test_voice_listener import _create_mock_config, _mock_input_devices
    from jarvis.listening import listener as module

    monkeypatch.setattr(module, 'FASTER_WHISPER_AVAILABLE', True)
    monkeypatch.setattr(module, 'MLX_WHISPER_AVAILABLE', False)
    audio = MagicMock()
    _mock_input_devices(audio, [{'name': 'Test microphone', 'max_input_channels': 1}])
    audio.InputStream.side_effect = RuntimeError('No physical microphone in test')
    monkeypatch.setattr(module, 'sd', audio)
    listener = module.VoiceListener(MagicMock(), _create_mock_config(whisper_device='cpu'),
                                    None, MagicMock())
    listener.cfg.whisper_min_confidence = 0.3
    listener.cfg.whisper_no_speech_threshold = 0.5
    monkeypatch.setattr(listener, '_start_llm_warmup', lambda: [])
    return listener, module


@pytest.mark.parametrize("transition", [
    "model-load", "stream-open", "stream-start", "permission-error", "inactive-input",
    "worker-handoff", "handoff-status-error", "worker-start-error",
])
def test_interrupted_startup_never_announces_listening(monkeypatch, capsys, transition):
    from types import SimpleNamespace

    listener, module = listener_for_loading(monkeypatch)
    listener.cfg.wake_word = "Jarvis"
    opened = []

    class OwnedStream:
        _active = False
        closed = False
        started = False
        fail_status_read = False

        @property
        def active(self):
            if self.fail_status_read:
                self.fail_status_read = False
                raise RuntimeError("Owned input status query failed")
            return self._active

        def start(self):
            if transition == "permission-error":
                raise PermissionError("Owned input denied access")
            if transition == "inactive-input":
                return
            self._active = True
            self.started = True
            if transition == "stream-start":
                listener.stop()

        def stop(self):
            self._active = False

        def close(self):
            self.closed = True

    def open_input(audio, rate, frame_ms, device, *, callback=None, **options):
        stream = OwnedStream()
        if callback is None:
            # The separate Windows permission probe stays synthetic.
            stream.start = lambda: None
        else:
            opened.append(stream)
            if transition == "stream-open":
                listener.stop()
        return stream, rate, 1

    def load_model(name, **options):
        if transition == "model-load":
            listener.stop()
        return SimpleNamespace(model=SimpleNamespace(device="cpu"))

    monkeypatch.setattr(module, "open_input_stream", open_input)
    monkeypatch.setattr(module, "_load_faster_whisper_model", load_model)
    monkeypatch.setattr(listener, "_decode_faster_whisper", lambda audio: ([], None))
    if transition == "inactive-input":
        # Bound the scenario even if the listener incorrectly enters capture.
        monkeypatch.setattr(listener, "_start_transcription_worker", listener.stop)
    elif transition in {"worker-handoff", "handoff-status-error"}:
        def worker_handoff():
            stream = opened[0]
            if transition == "worker-handoff":
                stream.stop()
            else:
                stream.fail_status_read = True

        monkeypatch.setattr(listener, "_start_transcription_worker", worker_handoff)
        monkeypatch.setattr(listener, "_start_audio_worker", lambda frame_ms: listener.stop())
    elif transition == "worker-start-error":
        start_thread = module.threading.Thread.start

        def start_worker(thread):
            if thread.name == "jarvis-whisper-transcription":
                raise RuntimeError("Owned transcription worker could not start")
            return start_thread(thread)

        monkeypatch.setattr(module.threading.Thread, "start", start_worker)
    listener.run()

    output = capsys.readouterr().out
    assert "Listening!" not in output
    if transition == "model-load":
        assert not opened
    else:
        stream, = opened
        assert stream.closed and not stream.active
        assert stream.started is (transition in {
            "stream-start", "worker-handoff", "handoff-status-error", "worker-start-error",
        })
        if transition == "permission-error":
            assert "Microphone access denied" in output
        elif transition in {"inactive-input", "worker-handoff", "handoff-status-error", "worker-start-error"}:
            assert "Failed to start recording" in output


def test_stop_during_windows_permission_probe_skips_voice_warmup(monkeypatch, capsys):
    from types import SimpleNamespace

    listener, module = listener_for_loading(monkeypatch)
    monkeypatch.setattr(module, "sys", SimpleNamespace(platform="win32"))
    closed = []

    def open_input(audio, rate, frame_ms, device, *, callback=None, serialise=True):
        assert callback is None and not serialise, "Continuous input opened after shutdown"
        return SimpleNamespace(start=listener.stop, stop=lambda: None, close=lambda: closed.append(True)), rate, 1

    def unexpected_warmup():
        pytest.fail("Voice warmup started after the listener stopped")

    monkeypatch.setattr(module, "open_input_stream", open_input)
    monkeypatch.setattr(listener, "_start_llm_warmup", unexpected_warmup)
    listener.run()

    assert closed == [True]
    assert "Listening!" not in capsys.readouterr().out


def test_failed_preparation_never_enters_model_or_audio_loading(monkeypatch, capsys):
    listener, module = listener_for_loading(monkeypatch)
    def fail_preparation(name):
        raise model_download.ModelDownloadError('worker_exit', 'download child aborted')
    monkeypatch.setattr(model_download, 'prepare_faster_whisper_model', fail_preparation)
    def unsafe_model(*args, **kwargs):
        pytest.fail('A failed isolated download must never reach WhisperModel')
    monkeypatch.setattr(module, 'WhisperModel', unsafe_model)
    listener.run()
    output = capsys.readouterr().out
    assert 'download child aborted' in output
    assert 'Listening!' not in output


def test_listener_passes_complete_path_and_forbids_network_loading(tmp_path, monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    listener, module = listener_for_loading(monkeypatch)
    ready = str(complete_model(tmp_path / 'ready'))
    monkeypatch.setattr(model_download, 'prepare_faster_whisper_model', lambda name: ready)
    def load(path, **options):
        assert path == ready
        assert options['local_files_only']
        def transcribe(audio, **kwargs):
            segment = SimpleNamespace(text='hello Jarvis', avg_logprob=0.0, no_speech_prob=0.0)
            return iter([segment]), SimpleNamespace(language='en')
        return SimpleNamespace(transcribe=transcribe, model=SimpleNamespace(device='cpu'))
    monkeypatch.setattr(module, 'WhisperModel', load)
    listener.run()
    assert listener._transcribe_audio(np.zeros(16000)) == ('hello Jarvis', 'en', ())


def test_runtime_cpu_recovery_uses_isolated_local_model(tmp_path, monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    listener, module = listener_for_loading(monkeypatch)
    listener._whisper_device = 'cuda'
    def broken_decode(*args, **kwargs):
        raise RuntimeError('CUDA runtime failed')
    listener.model = SimpleNamespace(transcribe=broken_decode)
    ready = str(complete_model(tmp_path / 'ready'))
    monkeypatch.setattr(model_download, 'prepare_faster_whisper_model', lambda name: ready)
    def load(path, **options):
        assert path == ready
        assert options['local_files_only']
        assert options['device'] == 'cpu'
        def transcribe(*args, **kwargs):
            segment = SimpleNamespace(text='recovered speech', avg_logprob=0.0, no_speech_prob=0.0)
            return iter([segment]), SimpleNamespace(language='en')
        return SimpleNamespace(transcribe=transcribe, model=SimpleNamespace(device='cpu'))
    monkeypatch.setattr(module, 'WhisperModel', load)
    assert listener._transcribe_audio(np.zeros(16000)) == ('recovered speech', 'en', ())


def test_local_directory_cannot_trigger_tokeniser_download(tmp_path, monkeypatch):
    model = complete_model(tmp_path / 'local')
    (model / 'tokenizer.json').unlink()
    import faster_whisper.utils
    def forbidden_download(*args, **kwargs):
        pytest.fail('An incomplete local directory must not access the Hub')
    monkeypatch.setattr(faster_whisper.utils, 'download_model', forbidden_download)
    with pytest.raises(model_download.ModelDownloadError) as failure:
        model_download.prepare_faster_whisper_model(str(model))
    assert failure.value.category == 'incomplete'


def test_local_directory_is_available_with_no_worker(tmp_path, monkeypatch):
    model = complete_model(tmp_path / 'local')
    def forbidden_worker(*args, **kwargs):
        pytest.fail('A complete local directory must not start a worker')
    monkeypatch.setattr(model_download, '_run_download_worker', forbidden_worker)
    assert model_download.prepare_faster_whisper_model(str(model)) == str(model)


@pytest.fixture
def retry_listener(monkeypatch, no_network):
    listener, module = listener_for_loading(monkeypatch)
    clock = MagicMock(wraps=time)
    clock.sleep.return_value = None
    monkeypatch.setattr(module, 'time', clock)
    return listener, module, clock.sleep


@pytest.mark.parametrize('category', ['rate_limit', 'incomplete_download'])
@pytest.mark.parametrize('background_wait', [False, True])
def test_retryable_preparation_recovers_before_listener_can_decode(tmp_path, monkeypatch, retry_listener, category, background_wait):
    import numpy as np
    from types import SimpleNamespace
    listener, module, pause = retry_listener
    ready = str(complete_model(tmp_path / 'ready'))
    detail = 'remote quota exhausted' if category == 'rate_limit' else 'required files missing'
    results = iter([model_download.ModelDownloadError(category, detail), ready])
    observed = []
    def prepare(name):
        result = next(results)
        if isinstance(result, Exception):
            raise result
        if background_wait:
            before = list(pause.call_args_list)
            worker = Thread(target=lambda: time.sleep(0.001))
            worker.start()
            worker.join(timeout=5)
            assert not worker.is_alive()
            observed.append((before, list(pause.call_args_list)))
        return result
    monkeypatch.setattr(model_download, 'prepare_faster_whisper_model', prepare)
    def load(path, **options):
        assert path == ready
        assert options['local_files_only']
        def transcribe(*args, **kwargs):
            segment = SimpleNamespace(text='speech after retry', avg_logprob=0.0, no_speech_prob=0.0)
            return iter([segment]), SimpleNamespace(language='en')
        return SimpleNamespace(transcribe=transcribe, model=SimpleNamespace(device='cpu'))
    monkeypatch.setattr(module, 'WhisperModel', load)
    listener.run()
    assert listener._transcribe_audio(np.zeros(16000)) == ('speech after retry', 'en', ())
    if background_wait:
        assert observed
        assert all(after == before for before, after in observed), 'An unrelated wait entered listener retry backoff'


def test_partial_cache_fallback_remains_retryable(tmp_path, monkeypatch):
    import requests
    import huggingface_hub
    from huggingface_hub.utils import HfHubHTTPError

    partial = tmp_path / 'partial'
    partial.mkdir()
    (partial / 'model.bin').write_bytes(b'partial weights')
    response = requests.Response()
    response.status_code = 429
    def snapshot(repo_id, **kwargs):
        if kwargs.get('local_files_only'):
            return str(partial)
        raise HfHubHTTPError('remote request rejected', response=response)
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', snapshot)
    class Result:
        value = None
        def send(self, value):
            self.value = value
        def close(self):
            pass
    connection = Result()
    model_download._download_worker(connection, 'small')
    assert connection.value[0:2] == ('error', 'incomplete_download')


@pytest.mark.parametrize('cached', [True, False])
@pytest.mark.parametrize('failure', ['rate_limit', 'network'])
def test_download_failure_uses_complete_cache_or_preserves_cause(tmp_path, monkeypatch, cached, failure):
    import requests
    import huggingface_hub
    from huggingface_hub.utils import HfHubHTTPError, LocalEntryNotFoundError

    ready = complete_model(tmp_path / 'cached')
    response = requests.Response()
    response.status_code = 429
    error = (HfHubHTTPError('remote request rejected', response=response)
             if failure == 'rate_limit' else requests.ConnectionError('offline'))

    def snapshot(repo_id, **kwargs):
        if not kwargs.get('local_files_only'):
            raise error
        if cached:
            return str(ready)
        raise LocalEntryNotFoundError('no cached model')

    monkeypatch.setattr(huggingface_hub, 'snapshot_download', snapshot)
    connection = MagicMock()
    model_download._download_worker(connection, 'small')
    outcome = connection.send.call_args.args[0]
    assert outcome == (('ready', str(ready), '') if cached else
                       ('error', failure, 'HTTP 429' if failure == 'rate_limit' else 'ConnectionError'))


def test_hub_metadata_fallback_to_partial_cache_remains_retryable(tmp_path, monkeypatch):
    import requests
    import huggingface_hub
    from huggingface_hub.utils import HfHubHTTPError
    from faster_whisper.utils import _MODELS

    root = tmp_path / ('models--' + _MODELS['small'].replace('/', '--'))
    snapshot = root / 'snapshots' / ('a' * 40)
    snapshot.mkdir(parents=True)
    (root / 'refs').mkdir()
    (root / 'refs' / 'main').write_text('a' * 40)
    (snapshot / 'model.bin').write_bytes(b'partial weights')
    monkeypatch.setattr(huggingface_hub.constants, 'HF_HUB_CACHE', str(tmp_path))
    response = requests.Response()
    response.status_code = 429
    def rejected_metadata(*args, **kwargs):
        raise HfHubHTTPError('metadata request rejected', response=response)
    monkeypatch.setattr(huggingface_hub.HfApi, 'repo_info', rejected_metadata)
    class Result:
        value = None
        def send(self, value):
            self.value = value
        def close(self):
            pass
    connection = Result()
    model_download._download_worker(connection, 'small')
    assert connection.value[0:2] == ('error', 'incomplete_download')


@pytest.mark.parametrize('category', ['worker_exit', 'timeout', 'download', 'disk_space', 'cache_access',
                                     'certificate', 'network'])
def test_retry_stops_when_preparation_becomes_non_retryable(monkeypatch, capsys, retry_listener, category):
    listener, module, _pause = retry_listener
    outcomes = iter([model_download.ModelDownloadError('incomplete_download', 'partial cache'),
                     model_download.ModelDownloadError(category, 'terminal preparation failure')])
    def prepare(name):
        try:
            raise next(outcomes)
        except StopIteration:
            pytest.fail('Terminal preparation failures must stop further download attempts')
    monkeypatch.setattr(model_download, 'prepare_faster_whisper_model', prepare)
    def forbidden_load(*args, **kwargs):
        pytest.fail('A failed preparation cannot reach the model constructor')
    monkeypatch.setattr(module, 'WhisperModel', forbidden_load)
    listener.run()
    output = capsys.readouterr().out
    assert 'terminal preparation failure' in output
    assert 'Listening!' not in output


def test_cache_recovery_stops_after_download_child_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    listener, module = listener_for_loading(monkeypatch)
    snapshot = complete_model(tmp_path / 'models--Test--whisper' / 'snapshots' / 'revision')
    outcomes = iter([str(snapshot), model_download.ModelDownloadError('worker_exit', 'child aborted')])
    def prepare(name):
        try:
            outcome = next(outcomes)
        except StopIteration:
            pytest.fail('Cache recovery must not repeat a failed download child across devices')
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    monkeypatch.setattr(model_download, 'prepare_faster_whisper_model', prepare)
    def corrupted(path, **options):
        raise RuntimeError(f"Unable to open file 'model.bin' in model '{snapshot}'")
    monkeypatch.setattr(module, 'WhisperModel', corrupted)
    listener.run()
    assert 'child aborted' in capsys.readouterr().out
    assert not snapshot.exists()


@pytest.mark.parametrize('category', ['timeout', 'worker_exit'])
def test_terminal_download_failure_explains_retained_cache_and_recovery(monkeypatch, capsys, category):
    def no_cache(*args, **kwargs):
        raise FileNotFoundError('fixture has no cached model')
    monkeypatch.setattr('faster_whisper.utils.download_model', no_cache)
    def fail_worker(*args):
        raise model_download.ModelDownloadError(category, 'fixture failure')
    monkeypatch.setattr(model_download, '_run_download_worker', fail_worker)
    with pytest.raises(model_download.ModelDownloadError) as failure:
        model_download.prepare_faster_whisper_model('small')
    assert failure.value.category == category
    output = capsys.readouterr().out.lower()
    assert 'cached files' in output
    assert 'restart jarvis' in output
    assert 'resume' in output
    if category == 'timeout':
        assert 'smaller' in output and 'settings' in output
