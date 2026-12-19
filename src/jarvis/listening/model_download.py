"""Prepare local Whisper files before GPU model initialisation."""

from os import stat_result
from pathlib import Path
from stat import S_ISDIR, S_ISREG

from jarvis.debug import debug_log


def prepare_mlx_model(repo: str) -> str:
    """Use the Hub cache and native byte progress, without its file-count bar."""
    from huggingface_hub import snapshot_download
    from tqdm.auto import tqdm

    class FileCounter(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)

    print("📥 Checking Whisper model files (first run may download a large model)...", flush=True)
    path = snapshot_download(repo_id=repo, tqdm_class=FileCounter)
    debug_log(f"Whisper model files available: {path}", "voice")
    print("🎤 Loading Whisper into memory and warming up speech recognition...", flush=True)
    return path


class ModelDownloadError(RuntimeError):
    """A model preparation failure with a stable recovery category."""

    def __init__(self, category: str, detail: str):
        self.category = category
        super().__init__(f"Whisper model download {category}: {detail}")


def _stat_if_present(path: Path) -> stat_result | None:
    try:
        return path.stat()
    except (FileNotFoundError, NotADirectoryError, ValueError):
        return None


def _faster_whisper_file_error(path: str) -> str | None:
    """Describe incomplete model files using only fixed public filenames."""
    root = Path(path)
    required = ('model.bin', 'config.json', 'tokenizer.json')

    def has_contents(file: Path) -> bool:
        info = _stat_if_present(file)
        return info is not None and S_ISREG(info.st_mode) and info.st_size > 0

    try:
        missing = [name for name in required if not has_contents(root / name)]
        # Unlike glob, directory iteration propagates a failed scan.
        if not any(file.match('vocabulary.*') and has_contents(file) for file in root.iterdir()):
            missing.append('vocabulary.*')
    except OSError:
        return 'required model files could not be checked'
    return f"missing or empty model files: {', '.join(missing)}" if missing else None


def _download_error_category(error: Exception) -> str:
    """Classify failures through the Hub's nested cache errors."""
    if isinstance(error, ModelDownloadError):
        return error.category

    import errno
    import ssl

    from requests.exceptions import (
        ConnectionError as RequestConnectionError, RequestException, Timeout,
    )
    from urllib3.exceptions import (
        NewConnectionError, ProtocolError, SSLError as UrllibSSLError,
        TimeoutError as UrllibTimeoutError,
    )

    try:
        from huggingface_hub.utils import httpx as hub_http
    except ImportError:
        import httpx as hub_http

    seen = set()
    errors = []
    pending = [error]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        errors.append(current)
        # Requests and urllib3 also store underlying exceptions in args/reason.
        pending.extend(item for item in (
            current.__cause__, current.__context__, getattr(current, 'reason', None),
            *current.args,
        ) if isinstance(item, BaseException))
    statuses = [getattr(getattr(item, 'response', None), 'status_code', None) for item in errors]
    if 429 in statuses:
        return 'rate_limit'
    filesystem_errors = [item for item in errors if isinstance(item, OSError)
                         and not isinstance(item, (ssl.SSLError, RequestException))]
    disk_errors = {errno.ENOSPC}
    if hasattr(errno, 'EDQUOT'):
        disk_errors.add(errno.EDQUOT)
    if any(item.errno in disk_errors or getattr(item, 'winerror', None) in (39, 112)
           for item in filesystem_errors):
        return 'disk_space'
    if any(item.errno in (errno.EACCES, errno.EPERM, errno.EROFS)
           or getattr(item, 'winerror', None) in (5, 1314)
           for item in filesystem_errors):
        return 'cache_access'
    if any(isinstance(item, ssl.SSLCertVerificationError) for item in errors):
        return 'certificate'
    network_errors = (
        RequestConnectionError, Timeout, NewConnectionError, ProtocolError,
        UrllibSSLError, UrllibTimeoutError, ssl.SSLError, TimeoutError,
        hub_http.NetworkError, hub_http.ProxyError, hub_http.RemoteProtocolError,
        hub_http.TimeoutException,
    )
    network_codes = {errno.ETIMEDOUT, errno.ECONNRESET, errno.ECONNREFUSED,
                     errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ECONNABORTED}
    if (any(isinstance(item, network_errors) for item in errors)
            or any(item.errno in network_codes for item in filesystem_errors)):
        return 'network'

    # Older adapters and Xet may supply the HTTP status only as text.
    for item, status in zip(errors, statuses):
        if status is not None:
            continue
        message = str(item).lstrip().casefold()
        if message == 'http 429' or message.startswith((
            '429 too many requests', '429 client error: too many requests',
            'http 429 ', 'http 429:',
        )):
            return 'rate_limit'
        description = message.partition(', domain:')[0]
        if (description.startswith('data processing error: cas service error')
                and 'http status client error (429 too many requests)' in description):
            return 'rate_limit'
    return 'download'


def is_whisper_rate_limited(error: Exception) -> bool:
    """Recognise a classified or explicit Hub HTTP 429 failure."""
    return _download_error_category(error) == 'rate_limit'


def _download_worker(connection, model_name: str) -> None:
    """Prepare Hub files in a spawn child without starting audio or the daemon."""
    try:
        from faster_whisper.utils import download_model
        from huggingface_hub.utils import HfHubHTTPError
        from requests.exceptions import ConnectionError

        try:
            path = download_model(model_name)
        except Exception as error:
            if (not isinstance(error, (HfHubHTTPError, ConnectionError))
                    and _download_error_category(error) not in ('network', 'certificate', 'rate_limit')):
                raise
            debug_log(f"Whisper download {type(error).__name__}, checking local cache", "voice")
            try:
                path = download_model(model_name, local_files_only=True)
            except Exception:
                path = None
            if path is None:
                # Preserve the original transport exception and its causes.
                raise
        if detail := _faster_whisper_file_error(path):
            connection.send(('error', 'incomplete_download', detail))
            return
        connection.send(('ready', path, ''))
    except Exception as error:
        category = _download_error_category(error)
        detail = 'HTTP 429' if category == 'rate_limit' else type(error).__name__
        connection.send(('error', category, detail))
    finally:
        connection.close()


def _run_download_worker(model_name: str, timeout_sec: float = 300) -> str:
    """Bound child execution and reap it before exposing its result."""
    import multiprocessing

    context = multiprocessing.get_context('spawn')
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_download_worker, args=(sender, model_name))
    started = False
    try:
        process.start()
        started = True
        sender.close()
        if not receiver.poll(timeout_sec):
            raise ModelDownloadError('timeout', 'download exceeded its time limit')
        try:
            result = receiver.recv()
        except EOFError:
            raise ModelDownloadError('worker_exit', 'download process exited without a result') from None
        process.join(timeout=1)
        if process.is_alive():
            raise ModelDownloadError('worker_exit', 'download process did not stop after its result')
        if process.exitcode != 0:
            raise ModelDownloadError('worker_exit', f'download process exited ({process.exitcode})')
        if not isinstance(result, tuple) or len(result) != 3:
            raise ModelDownloadError('worker_exit', 'invalid download result')
        status, value, detail = result
        if status == 'error':
            raise ModelDownloadError(value, detail)
        if status != 'ready' or not isinstance(value, str):
            raise ModelDownloadError('incomplete', 'required model files are missing')
        if detail := _faster_whisper_file_error(value):
            raise ModelDownloadError('incomplete', detail)
        return value
    except (OSError, RuntimeError) as error:
        if isinstance(error, ModelDownloadError):
            raise
        raise ModelDownloadError('worker_start', type(error).__name__) from error
    finally:
        sender.close()
        receiver.close()
        if started:
            if process.is_alive():
                process.terminate()
                process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join(timeout=1)
        # Shutdown may already hold the child for joining. Let the process
        # finaliser release its handle after the last owner drops its reference.
        del process


def prepare_faster_whisper_model(model_name: str) -> str:
    """Return complete local files, isolating every required network download."""
    from faster_whisper.utils import download_model

    try:
        model_status = _stat_if_present(Path(model_name))
    except OSError as error:
        category = _download_error_category(error)
        debug_log(f'Whisper configured model path check failed: {category}', 'voice')
        raise ModelDownloadError(category, 'configured model path could not be checked') from None
    if model_status is not None and S_ISDIR(model_status.st_mode):
        if detail := _faster_whisper_file_error(model_name):
            raise ModelDownloadError('incomplete', detail)
        return model_name
    try:
        path = download_model(model_name, local_files_only=True)
        if _faster_whisper_file_error(path) is None:
            debug_log('Whisper model files available in local cache', 'voice')
            return path
    except Exception as error:
        debug_log(f'Whisper local cache unavailable: {type(error).__name__}', 'voice')
    print('  📥 Checking Whisper model files (first run may download a large model)...', flush=True)
    debug_log('Starting isolated Whisper model download', 'voice')
    try:
        path = _run_download_worker(model_name)
    except ModelDownloadError as error:
        debug_log(f'Whisper download failed: {error.category}', 'voice')
        if error.category == 'disk_space':
            print('  💡 Free space on the model cache drive, or choose a smaller Whisper model '
                  'in Settings, then restart Jarvis. Any cached files have been kept.', flush=True)
        elif error.category == 'cache_access':
            print('  💡 Access was denied while preparing the speech model. Check cache folder permissions '
                  'and security software, then restart Jarvis. Any cached files have been kept.', flush=True)
        elif error.category == 'certificate':
            print('  💡 The speech model download could not verify the server certificate. '
                  'Check your proxy or security software certificate trust with your administrator, '
                  'then restart Jarvis. Any cached files have been kept.', flush=True)
        elif error.category == 'network':
            print('  💡 The speech model download connection failed. Check your connection, proxy '
                  'and firewall, then restart Jarvis to resume. Any cached files have been kept.', flush=True)
        elif error.category in ('timeout', 'worker_exit'):
            print('  💡 Any cached files have been kept. Check your connection and restart Jarvis '
                  'to resume the speech model download.', flush=True)
            if error.category == 'timeout':
                print('     🎤 For a smaller download, choose a smaller Whisper model in Settings.', flush=True)
            else:
                print('     📋 If the download process stops again, use Report Issue in Logs '
                      'to share what happened.', flush=True)
        raise
    debug_log('Whisper model files prepared by isolated download', 'voice')
    return path
