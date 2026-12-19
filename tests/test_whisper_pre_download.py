"""Downloads cannot take down the listener or admit incomplete model files."""
import os
import time
from threading import Thread
from unittest.mock import MagicMock
from pathlib import Path

import pytest

from jarvis.listening import model_download

pytestmark = pytest.mark.unit

XET_RATE_LIMIT = (
    "Data processing error: CAS service error : Reqwest Error: "
    "HTTP status client error (429 Too Many Requests), domain: "
    "https://example.invalid/owned-private-request"
)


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


def test_timed_out_worker_can_be_joined_by_concurrent_shutdown(monkeypatch):
    import multiprocessing

    context = multiprocessing.get_context('spawn')
    receiver, sender = context.Pipe(duplex=False)
    existing_children = set(multiprocessing.active_children())
    shutdown_children = []

    def poll_until_timeout(_timeout):
        # Model shutdown taking its child snapshot while the download is in flight.
        shutdown_children.extend(set(multiprocessing.active_children()) - existing_children)
        return False

    monkeypatch.setattr(receiver, 'poll', poll_until_timeout)
    monkeypatch.setattr(context, 'Pipe', lambda *, duplex: (receiver, sender))
    monkeypatch.setattr(model_download, '_download_worker', stalled_worker)

    with pytest.raises(model_download.ModelDownloadError, match='download timeout'):
        model_download._run_download_worker('small')

    child, = shutdown_children
    assert child not in multiprocessing.active_children()
    child.join(timeout=1)
    assert child.exitcode is not None


def test_successful_child_cannot_supply_incomplete_model(tmp_path, monkeypatch):
    snapshot = complete_model(tmp_path / 'private-snapshot')
    (snapshot / 'tokenizer.json').unlink()
    monkeypatch.setattr(model_download, '_download_worker', successful_worker, raising=False)
    with pytest.raises(model_download.ModelDownloadError) as failure:
        model_download._run_download_worker(str(snapshot), timeout_sec=5)
    assert failure.value.category == 'incomplete'
    assert 'tokenizer.json' in str(failure.value)
    assert 'private-snapshot' not in str(failure.value)


@pytest.mark.parametrize("message,expected", [
    ("HTTP 429", ("error", "rate_limit", "HTTP 429")),
    (XET_RATE_LIMIT, ("error", "rate_limit", "HTTP 429")),
    ("Could not read /owned/archive-429/model.bin", ("error", "download", "RuntimeError")),
    ("Could not read /owned/HTTP status client error (429 Too Many Requests)/model.bin",
     ("error", "download", "RuntimeError")),
], ids=["legacy-status", "xet-status", "private-path", "status-in-path"])
def test_download_child_classifies_legacy_status_without_returning_path(monkeypatch, message, expected):
    from unittest.mock import MagicMock
    import faster_whisper.utils

    def fail_download(model_name):
        raise RuntimeError(message)

    monkeypatch.setattr(faster_whisper.utils, "download_model", fail_download)
    connection = MagicMock()

    model_download._download_worker(connection, "small")

    assert connection.send.call_args.args == (expected,)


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


@pytest.mark.parametrize("backend", ["faster-whisper", "mlx"])
def test_native_model_error_with_429_in_its_path_does_not_back_off(monkeypatch, tmp_path, capsys, backend):
    from types import SimpleNamespace

    listener, module = listener_for_loading(monkeypatch)
    listener.cfg.whisper_backend = backend
    ready = complete_model(tmp_path / "archive-429")
    waits = []
    monkeypatch.setattr(module, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(module, "time", SimpleNamespace(
        time=time.time, monotonic=time.monotonic, sleep=waits.append,
    ))
    monkeypatch.setattr(model_download, "prepare_faster_whisper_model", lambda name: str(ready))
    monkeypatch.setattr(model_download, "prepare_mlx_model", lambda repo: str(ready))

    def fail_load(*args, **kwargs):
        raise RuntimeError(f"Unsupported model data in {ready}")

    monkeypatch.setattr(module, "WhisperModel", fail_load)
    monkeypatch.setattr(module, "MLX_WHISPER_AVAILABLE", True)
    monkeypatch.setattr(module, "mlx_whisper", SimpleNamespace(transcribe=fail_load), raising=False)
    listener.run()

    output = capsys.readouterr().out
    assert "Unsupported model data" in output
    assert "Rate limited by HuggingFace" not in output
    assert not waits
    assert "Listening!" not in output


def test_mlx_preparation_retries_a_wrapped_http_429(monkeypatch, tmp_path, capsys):
    from types import SimpleNamespace
    import requests

    listener, module = listener_for_loading(monkeypatch)
    listener.cfg.whisper_backend = "mlx"
    ready = complete_model(tmp_path / "owned-model")
    waits = []
    monkeypatch.setattr(module, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(module, "time", SimpleNamespace(
        time=time.time, monotonic=time.monotonic, sleep=waits.append,
    ))
    monkeypatch.setattr(module, "MLX_WHISPER_AVAILABLE", True)
    monkeypatch.setattr(module, "mlx_whisper", SimpleNamespace(
        transcribe=lambda *args, **kwargs: {"text": "owned probe"},
    ), raising=False)
    response = requests.Response()
    response.status_code = 429

    def prepare(repo):
        if not waits:
            try:
                raise requests.HTTPError("Upstream unavailable", response=response)
            except requests.HTTPError as error:
                raise RuntimeError("Could not initialise local model cache") from error
        return str(ready)

    monkeypatch.setattr(model_download, "prepare_mlx_model", prepare)
    listener.run()

    assert waits == [2]
    assert "Rate limited by HuggingFace" in capsys.readouterr().out
    assert listener._mlx_model_repo == str(ready)


def test_mlx_xet_rate_limit_limits_retries_and_omits_url(monkeypatch, capsys):
    from types import SimpleNamespace

    listener, module = listener_for_loading(monkeypatch)
    listener.cfg.whisper_backend = 'mlx'
    waits = []
    logged = []
    monkeypatch.setattr(module, 'sys', SimpleNamespace(platform='linux'))
    monkeypatch.setattr(module, 'time', SimpleNamespace(
        time=time.time, monotonic=time.monotonic, sleep=waits.append,
    ))
    monkeypatch.setattr(module, 'MLX_WHISPER_AVAILABLE', True)
    monkeypatch.setattr(module, 'debug_log', lambda message, category: logged.append(message))

    def prepare(repo):
        raise RuntimeError(XET_RATE_LIMIT)

    monkeypatch.setattr(model_download, 'prepare_mlx_model', prepare)
    listener.run()

    assert waits == [2, 4, 8, 16]
    output = capsys.readouterr().out
    assert 'Please wait a few minutes and restart' in output
    assert 'owned-private-request' not in output
    assert all('owned-private-request' not in entry for entry in logged)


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


@pytest.mark.parametrize('memory_failure', ['mkl', 'python'])
@pytest.mark.parametrize('explicit_model', [False, True])
def test_model_allocation_failure_gives_recovery_guidance(
    tmp_path, monkeypatch, capsys, memory_failure, explicit_model,
):
    listener, module = listener_for_loading(monkeypatch)
    cache = complete_model(tmp_path / 'private-model')
    if explicit_model:
        listener.cfg.whisper_model = str(cache)

        def forbidden_download(*args, **kwargs):
            pytest.fail('A complete configured local model must stay offline')

        monkeypatch.setattr('faster_whisper.utils.download_model', forbidden_download)
    else:
        monkeypatch.setattr(model_download, 'prepare_faster_whisper_model', lambda name: str(cache))
    configured_model = listener.cfg.whisper_model

    def fail_model_load(*args, **kwargs):
        if memory_failure == 'mkl':
            raise RuntimeError(f'mkl_malloc: failed to allocate memory ({cache})')
        raise MemoryError(str(cache))

    monkeypatch.setattr(module, 'WhisperModel', fail_model_load)
    listener.run()

    output = capsys.readouterr().out
    assert 'Failed to load Whisper model' in output
    assert 'allocate memory' in output
    assert 'smaller Whisper model in Settings' in output
    assert 'restart Jarvis' in output
    assert str(cache) not in output
    assert 'Listening!' not in output
    assert listener.cfg.whisper_model == configured_model
    assert (cache / 'model.bin').read_bytes() == b'{}'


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


def test_cpu_recovery_reports_allocation_failure(tmp_path, monkeypatch, capsys):
    import numpy as np

    listener, module = listener_for_loading(monkeypatch)
    listener._whisper_device = 'cuda'
    listener.model = MagicMock()
    listener.model.transcribe.side_effect = RuntimeError('CUDA runtime failed')
    cache = complete_model(tmp_path / 'private-cpu-model')
    monkeypatch.setattr(model_download, 'prepare_faster_whisper_model', lambda name: str(cache))

    def fail_cpu_load(*args, **kwargs):
        raise MemoryError(str(cache))

    monkeypatch.setattr(module, 'WhisperModel', fail_cpu_load)
    assert listener._transcribe_audio(np.zeros(16000)) == ('', None, ())
    output = capsys.readouterr().out
    assert output.count('smaller Whisper model in Settings') == 1
    assert str(cache) not in output


def test_local_directory_cannot_trigger_tokeniser_download(tmp_path, monkeypatch):
    model = complete_model(tmp_path / 'local')
    (model / 'tokenizer.json').write_bytes(b'')
    import faster_whisper.utils
    def forbidden_download(*args, **kwargs):
        pytest.fail('An incomplete local directory must not access the Hub')
    monkeypatch.setattr(faster_whisper.utils, 'download_model', forbidden_download)
    with pytest.raises(model_download.ModelDownloadError) as failure:
        model_download.prepare_faster_whisper_model(str(model))
    assert failure.value.category == 'incomplete'
    assert 'tokenizer.json' in str(failure.value)
    assert str(model) not in str(failure.value)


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
    status, category, detail = connection.value
    assert (status, category) == ('error', 'incomplete_download')
    assert all(name in detail for name in ('config.json', 'tokenizer.json', 'vocabulary.*'))
    assert 'model.bin' not in detail
    assert str(partial) not in detail


def test_unreadable_snapshot_does_not_report_missing_vocabulary(tmp_path, monkeypatch):
    import errno
    import faster_whisper.utils

    snapshot = complete_model(tmp_path / 'private-cache')

    def deny_snapshot_scan(scan):
        def scan_directory(path='.'):
            if not isinstance(path, int) and os.fsdecode(path) == str(snapshot):
                raise PermissionError(errno.EACCES, 'Synthetic scan denial', str(snapshot))
            return scan(path)

        return scan_directory

    monkeypatch.setattr(os, 'scandir', deny_snapshot_scan(os.scandir))
    monkeypatch.setattr(os, 'listdir', deny_snapshot_scan(os.listdir))
    monkeypatch.setattr(faster_whisper.utils, 'download_model', lambda name: str(snapshot))
    connection = MagicMock()
    model_download._download_worker(connection, 'small')
    status, category, detail = connection.send.call_args.args[0]
    assert (status, category) == ('error', 'incomplete_download')
    assert detail == 'required model files could not be checked'


def test_unreadable_required_file_does_not_report_a_missing_file(tmp_path, monkeypatch):
    import errno
    import faster_whisper.utils

    snapshot = complete_model(tmp_path / 'private-snapshot')
    tokeniser = snapshot / 'tokenizer.json'
    stat, is_file = Path.stat, Path.is_file

    def deny_tokeniser_stat(path, *args, **kwargs):
        if path == tokeniser:
            raise PermissionError(errno.EACCES, 'Synthetic stat denial', str(path))
        return stat(path, *args, **kwargs)

    def suppress_lookup_error(path):
        # Python 3.14's file predicate suppresses filesystem errors.
        return path != tokeniser and is_file(path)

    monkeypatch.setattr(Path, 'stat', deny_tokeniser_stat)
    monkeypatch.setattr(Path, 'is_file', suppress_lookup_error)
    monkeypatch.setattr(faster_whisper.utils, 'download_model', lambda name: str(snapshot))
    connection = MagicMock()
    model_download._download_worker(connection, 'small')
    assert connection.send.call_args.args[0] == (
        'error', 'incomplete_download', 'required model files could not be checked',
    )


def test_unreadable_explicit_model_path_is_private_and_does_not_download(tmp_path, monkeypatch):
    import errno
    import faster_whisper.utils

    snapshot = complete_model(tmp_path / 'private-model')
    stat = Path.stat

    def deny_snapshot_stat(path, *args, **kwargs):
        if path == snapshot:
            raise PermissionError(errno.EACCES, 'Synthetic root stat denial', str(path))
        return stat(path, *args, **kwargs)

    def forbid_download(*args, **kwargs):
        pytest.fail('An unreadable local path must not be sent to the Hub')

    monkeypatch.setattr(Path, 'stat', deny_snapshot_stat)
    monkeypatch.setattr(faster_whisper.utils, 'download_model', forbid_download)
    with pytest.raises(model_download.ModelDownloadError) as failure:
        model_download.prepare_faster_whisper_model(str(snapshot))
    assert failure.value.category == 'cache_access'
    assert str(snapshot) not in str(failure.value)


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


@pytest.mark.parametrize('failure', ['invalid model data', 'unsupported compute type'])
def test_native_failure_after_rate_limit_uses_local_recovery(
    tmp_path, monkeypatch, capsys, retry_listener, failure,
):
    from types import SimpleNamespace

    listener, module, pause = retry_listener
    listener.cfg.whisper_compute_type = 'float16'
    ready = str(complete_model(tmp_path / 'archive-429'))
    preparations = []

    def prepare(name):
        preparations.append(name)
        if len(preparations) == 1:
            raise model_download.ModelDownloadError('rate_limit', 'HTTP 429')
        return ready

    model = SimpleNamespace(
        model=SimpleNamespace(device='cpu'),
        transcribe=lambda *args, **kwargs: ([], SimpleNamespace(language='en')),
    )

    def load(path, *, compute_type, **kwargs):
        if compute_type == listener.cfg.whisper_compute_type:
            raise RuntimeError(f'{failure} in {path}')
        return model

    monkeypatch.setattr(model_download, 'prepare_faster_whisper_model', prepare)
    monkeypatch.setattr(module, 'WhisperModel', load)
    listener.run()

    assert [call.args for call in pause.call_args_list] == [(2,)]
    output = capsys.readouterr().out
    if failure == 'invalid model data':
        assert len(preparations) == 2
        assert failure in output
        assert 'Please wait a few minutes' not in output
        assert 'Listening!' not in output
    else:
        assert len(preparations) == 3
        assert "Using 'float32' compute type" in output
        assert listener.model is model


def test_retry_notice_uses_latest_preparation_failure(monkeypatch, capsys, retry_listener):
    listener, module, pause = retry_listener
    outcomes = iter([
        model_download.ModelDownloadError('rate_limit', 'HTTP 429'),
        model_download.ModelDownloadError('incomplete_download', 'partial cache'),
        model_download.ModelDownloadError('cache_access', 'cache is read only'),
    ])

    def prepare(name):
        raise next(outcomes)

    monkeypatch.setattr(model_download, 'prepare_faster_whisper_model', prepare)
    listener.run()

    assert [call.args for call in pause.call_args_list] == [(2,), (4,)]
    output = capsys.readouterr().out
    assert 'Rate limited by HuggingFace, retrying in 2s' in output
    assert 'Whisper download is incomplete, retrying in 4s' in output
    assert 'cache is read only' in output


@pytest.mark.parametrize('initial_failure', ['rate_limit', 'incomplete_download', 'corrupt_cache'])
def test_startup_does_not_retry_or_discard_cache_after_allocation_failure(
    tmp_path, monkeypatch, capsys, retry_listener, initial_failure,
):
    listener, module, _pause = retry_listener
    monkeypatch.setattr('huggingface_hub.constants.HF_HUB_CACHE', str(tmp_path))
    original = complete_model(tmp_path / 'models--Test--whisper' / 'snapshots' / 'original')
    restored = tmp_path / 'models--Test--whisper' / 'snapshots' / 'restored'
    first = (str(original) if initial_failure == 'corrupt_cache'
             else model_download.ModelDownloadError(initial_failure, 'initial preparation failure'))
    outcomes = iter([first, str(restored)])

    def prepare(name):
        try:
            outcome = next(outcomes)
        except StopIteration:
            pytest.fail('Allocation failure must stop further model preparation')
        if isinstance(outcome, Exception):
            raise outcome
        return str(complete_model(Path(outcome)))

    def load(path, **options):
        if path == str(original):
            raise RuntimeError(f"Unable to open file 'model.bin' in model '{original}'")
        raise MemoryError(str(restored))

    monkeypatch.setattr(model_download, 'prepare_faster_whisper_model', prepare)
    monkeypatch.setattr(module, 'WhisperModel', load)
    listener.run()
    output = capsys.readouterr().out
    assert output.count('smaller Whisper model in Settings') == 1
    assert 'manually deleting' not in output
    assert 'Listening!' not in output
    assert (restored / 'model.bin').read_bytes() == b'{}'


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


@pytest.mark.parametrize('error_type', ['ConnectError', 'ReadTimeout', 'ProxyError', 'RemoteProtocolError'])
@pytest.mark.parametrize('complete_cache', [True, False])
def test_httpx_transport_failure_uses_cached_snapshot_or_reports_network(
    tmp_path, monkeypatch, error_type, complete_cache,
):
    import faster_whisper.utils
    try:
        from huggingface_hub.utils import httpx
    except ImportError:
        import httpx
    from huggingface_hub.utils import LocalEntryNotFoundError

    snapshot = complete_model(tmp_path / 'owned-snapshot')
    observed = []

    def download(*_args, local_files_only=False, **_kwargs):
        observed.append(local_files_only)
        if not local_files_only:
            raise getattr(httpx, error_type)(f'Synthetic transport detail {tmp_path}')
        if not complete_cache:
            raise LocalEntryNotFoundError('No model is cached')
        return str(snapshot)

    monkeypatch.setattr(faster_whisper.utils, 'download_model', download)
    result = MagicMock()

    model_download._download_worker(result, 'small')

    assert observed == [False, True]
    assert result.send.call_args.args[0] == (
        ('ready', str(snapshot), '') if complete_cache else ('error', 'network', error_type)
    )


@pytest.mark.parametrize('explicit_cause', [True, False])
def test_httpx_certificate_failure_retains_original_cause_when_cache_is_missing(
    tmp_path, monkeypatch, explicit_cause,
):
    import ssl

    import faster_whisper.utils
    try:
        from huggingface_hub.utils import httpx
    except ImportError:
        import httpx
    from huggingface_hub.utils import LocalEntryNotFoundError

    observed = []

    def download(*_args, local_files_only=False, **_kwargs):
        observed.append(local_files_only)
        if local_files_only:
            raise LocalEntryNotFoundError('No model is cached')
        try:
            raise ssl.SSLCertVerificationError(1, f'Synthetic certificate failure at {tmp_path}')
        except ssl.SSLCertVerificationError as certificate:
            if explicit_cause:
                raise httpx.ConnectError('The TLS connection failed') from certificate
            raise httpx.ConnectError('The TLS connection failed')

    monkeypatch.setattr(faster_whisper.utils, 'download_model', download)
    result = MagicMock()

    model_download._download_worker(result, 'small')

    assert observed == [False, True]
    assert result.send.call_args.args[0] == ('error', 'certificate', 'ConnectError')
