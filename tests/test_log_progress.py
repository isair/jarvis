"""Readable download output and desktop progress presentation."""

import io
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import MagicMock
import pytest

from desktop_app.log_output import LogStream, parse_progress

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_network")]


@pytest.fixture
def owned_clock(monkeypatch):
    def install(owner, now):
        clock = [now]
        module_clock = MagicMock(wraps=time)
        module_clock.monotonic.side_effect = lambda: clock[0]
        monkeypatch.setattr(owner, 'time', module_clock)
        return clock
    return install


def sample_background_clock():
    def sample():
        before = time.monotonic()
        Event().wait(0.001)
        return before, time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(sample).result(timeout=5)


def test_optional_location_warning_uses_warning_colour(qapp):
    from desktop_app.app import LogViewerWindow
    from desktop_app.themes import COLORS
    from PyQt6.QtGui import QColor
    window = LogViewerWindow()
    message = '⚠️ 📍 Optional location features unavailable. Add a GeoLite2 database in Setup → Location.'
    window.append_log(message + '\n')
    cursor = window.log_display.document().find('Optional location features unavailable')
    assert not cursor.isNull()
    assert cursor.charFormat().foreground().color() == QColor(COLORS['warning_light'])
    window.close()


@pytest.mark.parametrize('ready_message', [
    "     🎤 MLX Whisper 'medium' ready (Apple Silicon GPU)",
    '🎙️  Listening! Try:',
])
def test_ready_dismisses_preparation_card_and_preserves_log(qapp, ready_message):
    from desktop_app.app import LogViewerWindow
    window = LogViewerWindow()
    window.append_log('🎤 Loading Whisper into memory and warming up speech recognition...\n')
    assert not window.download_card.isHidden()
    window.append_log(ready_message + '\n')
    assert window.download_card.isHidden()
    assert ready_message in window.log_display.toPlainText()
    window.append_log('🚀 Jarvis daemon started\n')
    window.append_log('📥 Checking Whisper model files (first run may download a large model)...\n')
    assert not window.download_card.isHidden()
    window.close()


def test_last_download_completion_dismisses_card(qapp):
    from desktop_app.app import LogViewerWindow
    window = LogViewerWindow()
    window.append_log('weights.npz: 20%|xx| 2M/10M [00:02<00:08, 1MB/s]\n')
    window.append_log('weights.npz: 100%|xxxxxxxxxx| 10M/10M [00:10<00:00, 1MB/s]\n')
    assert window.download_card.isHidden()
    assert 'Downloaded weights.npz' in window.log_display.toPlainText()
    # Terminal libraries can repeat their final update while closing.
    window.append_log('weights.npz: 100%|xxxxxxxxxx| 10M/10M [00:10<00:00, 1MB/s]\n')
    assert window.download_card.isHidden()
    window.close()


def test_stream_handles_terminal_updates_and_partial_lines():
    lines = []
    stream = LogStream(lines.append)
    stream.write("hello")
    stream.write(" world\n\rweights: 10%|x| 1M/10M [00:01<00:09, 1MB/s]")
    stream.flush()
    stream.write("\x1b[A\rweights: 20%|xx| 2M/10M [00:02<00:08, 1MB/s]\n")
    assert lines == ["hello world\n", "weights: 10%|x| 1M/10M [00:01<00:09, 1MB/s]\n",
                     "weights: 20%|xx| 2M/10M [00:02<00:08, 1MB/s]\n"]


def test_progress_preserves_byte_counts_and_rate():
    result = parse_progress("weights.npz:  24%|██▍| 366M/1.52G [00:30<01:35, 12.1MB/s]")
    assert result.name == "weights.npz"
    assert result.percent == 24
    assert "366M/1.52G" in result.detail
    assert "12.1MB/s" in result.detail
    assert parse_progress("❌ Download failed: connection lost") is None


def test_progress_card_coalesces_updates_and_keeps_errors(qapp):
    from desktop_app.app import LogViewerWindow
    window = LogViewerWindow()
    window.append_log("weights.npz: 10%|x| 1M/10M [00:01<00:09, 1MB/s]\n")
    window.append_log("weights.npz: 20%|xx| 2M/10M [00:02<00:08, 1MB/s]\n")
    window.append_log("⚠️ Optional feature unavailable\n")
    assert window.download_bar.value() == 20
    assert "2M/10M" in window.download_detail.text()
    assert "10%" not in window.log_display.toPlainText()
    assert "Optional feature unavailable" in window.log_display.toPlainText()
    window.append_log("weights.npz: 100%|xxxxxxxxxx| 10M/10M [00:10<00:00, 1MB/s]\n")
    window.append_log("weights.npz: 100%|xxxxxxxxxx| 10M/10M [00:10<00:00, 1MB/s]\n")
    assert window.log_display.toPlainText().count("Downloaded weights.npz") == 1
    window.clear_logs()
    assert window.download_card.isHidden()
    window.close()


def test_cached_whisper_path_and_loading_message(monkeypatch, capsys, tmp_path):
    from jarvis.listening.model_download import prepare_mlx_model
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: str(tmp_path))
    assert prepare_mlx_model("test/whisper") == str(tmp_path)
    output = capsys.readouterr().out
    assert "Checking Whisper model files" in output
    assert "Loading Whisper into memory" in output


def test_download_failure_does_not_claim_model_loaded(monkeypatch, capsys):
    from jarvis.listening.model_download import prepare_mlx_model
    import huggingface_hub
    import pytest
    def fail(**kwargs):
        raise OSError("offline")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail)
    with pytest.raises(OSError):
        prepare_mlx_model("test/whisper")
    assert "Loading Whisper into memory" not in capsys.readouterr().out


def test_completion_of_small_file_does_not_hide_active_download(qapp):
    from desktop_app.app import LogViewerWindow
    window = LogViewerWindow()
    window.append_log("weights.npz: 20%|xx| 2M/10M [00:02<00:08, 1MB/s]\n")
    window.append_log("config.json: 100%|xxx| 2k/2k [00:01<00:00, 2kB/s]\n")
    assert not window.download_card.isHidden()
    assert "weights.npz" in window.download_title.text()
    assert window.download_bar.value() == 20
    window.close()


def test_unknown_size_is_indeterminate(qapp):
    from desktop_app.app import LogViewerWindow
    window = LogViewerWindow()
    window.append_log("weights.npz: 12.0MB [00:03, 4.0MB/s]\n")
    assert window.download_bar.maximum() == 0
    assert "12.0MB" in window.download_detail.text()
    window.close()


@pytest.mark.parametrize("background_wait", [False, True])
def test_slow_download_does_not_fake_progress(qapp, owned_clock, background_wait):
    from desktop_app import app
    clock = owned_clock(app, 1000.0)
    observed = sample_background_clock() if background_wait else None
    window = app.LogViewerWindow()
    window.append_log("weights.npz: 20%|xx| 2M/10M [00:02<00:08, 1MB/s]\n")
    clock[0] += 30
    window._refresh_download_status()
    assert "No new progress for 30s" in window.download_detail.text()
    assert window.download_bar.value() == 20
    window.close()

    if background_wait:
        assert observed[1] > observed[0], "The progress clock froze an unrelated worker"


def test_native_hub_byte_progress_reaches_non_terminal_desktop(monkeypatch):
    """Exercise the installed Hub HTTP transport without network or model data."""
    from desktop_app import app  # Configures non-terminal progress before daemon launch.
    from huggingface_hub.file_download import http_get
    from unittest.mock import Mock
    response = Mock(status_code=200, headers={"Content-Length": "1000000"})
    response.iter_content.return_value = [b"x" * 1_000_000]
    monkeypatch.setattr("huggingface_hub.file_download._request_wrapper", lambda **kw: response)
    lines = []
    monkeypatch.setattr("sys.stderr", LogStream(lines.append))
    destination = io.BytesIO()
    http_get("https://example.invalid/model", destination, displayed_filename="weights.npz")
    progress = [parse_progress(line) for line in lines if parse_progress(line)]
    assert progress[-1].percent == 100
    assert "1.00M/1.00M" in progress[-1].detail
    assert len(destination.getvalue()) == 1_000_000


@pytest.mark.parametrize("known_size", [True, False])
@pytest.mark.parametrize("background_wait", [False, True])
def test_piper_updates_are_throttled_and_complete(tmp_path, monkeypatch, owned_clock, known_size, background_wait):
    from jarvis.output import tts
    from unittest.mock import Mock
    response = Mock(headers={"content-length": "1000000"} if known_size else {})
    response.iter_content.side_effect = lambda **kw: iter([b"x" * 1000] * 1000)
    monkeypatch.setattr("requests.get", lambda *args, **kwargs: response)
    monkeypatch.setattr(tts, "_get_piper_models_dir", lambda: tmp_path)
    owned_clock(tts, 1.0)
    observed = sample_background_clock() if background_wait else None
    logs = []
    assert tts._download_piper_voice("en_GB-alan-medium", logs.append)
    assert len(logs) < 15
    assert (tmp_path / "en_GB-alan-medium.onnx").stat().st_size == 1_000_000
    assert any("100%" in line if known_size else "total size unknown" in line for line in logs)
    if background_wait:
        assert observed[1] > observed[0], "The download clock froze an unrelated worker"


def test_loading_then_failure_is_not_reported_as_ready(qapp):
    from desktop_app.app import LogViewerWindow
    window = LogViewerWindow()
    window.append_log("🎤 Loading Whisper into memory and warming up speech recognition...\n")
    assert window.download_bar.maximum() == 0
    window.append_log("❌ Failed to initialise MLX Whisper: not enough memory\n")
    assert window.download_bar.maximum() == 100
    assert window.download_bar.format() == 'Interrupted'
    assert 'not enough memory' in window.log_display.toPlainText()
    window.close()


def test_report_preview_redacts_progress_details(qapp, monkeypatch):
    from desktop_app.app import LogViewerWindow
    from desktop_app.issue_report import IssueReportDialog
    window = LogViewerWindow()
    window.append_log("weights.npz: 20%|xx| 2M/10M · token=private-value\n")
    reviewed = []
    def inspect_preview(dialog):
        dialog.problem_input.setPlainText('The download is stuck')
        dialog.review_button.click()
        dialog.details_button.click()
        reviewed.append(dialog.technical_preview.toPlainText())
        dialog.reject()
    monkeypatch.setattr(IssueReportDialog, 'exec', inspect_preview)
    window._report_issue()
    body = reviewed[0]
    assert 'private-value' not in body
    assert '2M/10M' in body
    assert '[REDACTED]' in body
    window.close()


def test_subprocess_carriage_returns_reach_progress_card(qapp):
    import subprocess
    import sys
    from desktop_app.app import LogViewerWindow
    window = LogViewerWindow()
    process = subprocess.Popen(
        [sys.executable, '-c', "print('\\rweights.npz: 20%|xx| 2M/10M [00:02<00:08, 1MB/s]\\rweights.npz: 30%|xxx| 3M/10M [00:03<00:07, 1MB/s]')"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    for line in process.stdout:
        window.append_log(line)
    process.wait(timeout=5)
    assert window.download_bar.value() == 30
    assert window.log_display.toPlainText().count('Downloading weights.npz') == 1
    window.close()


def test_native_xet_byte_progress_reaches_desktop(monkeypatch, tmp_path):
    """The large-file transport reports bytes as well as ordinary HTTP."""
    from desktop_app import app
    from huggingface_hub.file_download import xet_get
    from types import SimpleNamespace
    import sys
    connection = SimpleNamespace(endpoint='unused', access_token='unused', expiration_unix_epoch=0)
    monkeypatch.setattr('huggingface_hub.file_download.refresh_xet_connection_info', lambda **kw: connection)
    def download_files(*args, **kwargs):
        kwargs['progress_updater'][0](250_000)
        kwargs['progress_updater'][0](750_000)
    monkeypatch.setitem(sys.modules, 'hf_xet', SimpleNamespace(
        PyXetDownloadInfo=lambda **kwargs: kwargs, download_files=download_files,
    ))
    lines = []
    monkeypatch.setattr('sys.stderr', LogStream(lines.append))
    xet_get(incomplete_path=tmp_path / 'weights.incomplete',
            xet_file_data=SimpleNamespace(file_hash='unused'), headers={},
            expected_size=1_000_000, displayed_filename='weights.npz')
    progress = [parse_progress(line) for line in lines if parse_progress(line)]
    assert progress[-1].percent == 100
    assert '1.00M/1.00M' in progress[-1].detail


@pytest.mark.usefixtures('no_network')
@pytest.mark.parametrize('outcomes', [
    ('timeout',),
    ('rate_limit', 'worker_exit'),
    ('incomplete_download',) * 5,
])
def test_faster_whisper_startup_failure_ends_download_progress(qapp, monkeypatch, capsys, outcomes):
    import time
    from types import SimpleNamespace
    import faster_whisper.utils
    from desktop_app.app import LogViewerWindow
    from jarvis.listening import model_download
    from test_whisper_pre_download import listener_for_loading

    listener, voice = listener_for_loading(monkeypatch)
    clock = SimpleNamespace(**vars(time))
    clock.sleep = lambda seconds: None
    monkeypatch.setattr(voice, 'time', clock)
    remaining = iter(outcomes)

    def no_cached_model(*args, **kwargs):
        raise FileNotFoundError('Owned cache has no complete model')

    def failed_worker(*args, **kwargs):
        try:
            category = next(remaining)
        except StopIteration:
            pytest.fail('Unexpected extra model download')
        print('model.bin: 40%|xxxx| 4M/10M [00:04<00:06, 1MB/s]', flush=True)
        raise model_download.ModelDownloadError(category, 'Owned startup failure')

    monkeypatch.setattr(faster_whisper.utils, 'download_model', no_cached_model)
    monkeypatch.setattr(model_download, '_run_download_worker', failed_worker)
    monkeypatch.setattr(voice, 'WhisperModel', lambda *a, **kw: pytest.fail('Unexpected model load'))
    listener.run()
    assert not list(remaining)

    window = LogViewerWindow()
    try:
        window.append_log(capsys.readouterr().out)
        assert 'Owned startup failure' in window.log_display.toPlainText()
        assert not window._progress_timer.isActive()
        assert window.download_bar.format() == 'Interrupted'
    finally:
        window.close()


def test_indented_faster_whisper_preparation_shows_unknown_progress(qapp):
    from desktop_app.app import LogViewerWindow

    window = LogViewerWindow()
    try:
        window.append_log("  📥 Checking Whisper model files (first run may download a large model)...\n")
        assert not window.download_card.isHidden()
        assert window.download_bar.maximum() == 0
    finally:
        window.close()


@pytest.mark.usefixtures('no_network')
@pytest.mark.parametrize('cache_cleared', [False, True])
def test_recoverable_whisper_cache_failure_keeps_startup_active(qapp, monkeypatch, capsys,
                                                               tmp_path, cache_cleared):
    from types import SimpleNamespace
    from desktop_app.app import LogViewerWindow
    from jarvis.listening import model_download
    from test_whisper_pre_download import listener_for_loading

    listener, voice = listener_for_loading(monkeypatch)
    window = LogViewerWindow()
    attempts, recovered = [], []

    def prepare(name, **kwargs):
        attempts.append(name)
        if len(attempts) == 1:
            print('  📥 Checking Whisper model files (first run may download a large model)...')
        elif cache_cleared and len(attempts) == 2:
            raise model_download.ModelDownloadError('rate_limit', 'Owned retry limit')
        else:
            window.append_log(capsys.readouterr().out)
            recovered.append(window.download_bar.format())
        return str(tmp_path)

    def construct(*args, **kwargs):
        if len(attempts) == 1:
            raise RuntimeError(f"Unable to open file '{tmp_path / 'Download error models' / 'model.bin'}'")
        return SimpleNamespace(transcribe=lambda *a, **kw: ([], None))

    monkeypatch.setattr(model_download, 'prepare_faster_whisper_model', prepare)
    monkeypatch.setattr(voice, 'WhisperModel', construct)
    monkeypatch.setattr(voice, '_clear_corrupted_whisper_cache', lambda error: cache_cleared)

    def fail_input(*a, **kw):
        raise OSError('Owned microphone cannot open')

    monkeypatch.setattr(voice, 'open_input_stream', fail_input)
    try:
        listener.run()
        assert recovered and recovered[0] != 'Interrupted'
    finally:
        window.close()


@pytest.mark.usefixtures('no_network')
@pytest.mark.parametrize('model_folder', [
    'owned-model', 'Download failed models', 'Daemon stopped models',
    'MLX Whisper ready (Apple Silicon GPU)',
])
def test_faster_whisper_loading_then_input_failure_ends_progress(
        qapp, monkeypatch, capsys, tmp_path, model_folder):
    from types import SimpleNamespace
    import faster_whisper.utils
    from desktop_app.app import LogViewerWindow
    from jarvis.listening import model_download
    from test_whisper_pre_download import complete_model, listener_for_loading

    listener, voice = listener_for_loading(monkeypatch)
    ready = complete_model(tmp_path / model_folder)
    if model_folder != 'owned-model':
        listener.cfg.whisper_model = str(ready)
    window = LogViewerWindow()
    loading = []

    def no_cached_model(*a, **kw):
        raise FileNotFoundError('Owned cache miss')

    def construct(*a, **kw):
        window.append_log(capsys.readouterr().out)
        loading.append(window.download_title.text())
        loading.append(window.download_detail.text())
        loading.append(window.download_bar.format())
        return SimpleNamespace(transcribe=lambda *a, **kw: ([], None))

    def fail_input(*a, **kw):
        raise OSError('Owned microphone cannot open')

    monkeypatch.setattr(faster_whisper.utils, 'download_model', no_cached_model)
    monkeypatch.setattr(model_download, '_run_download_worker', lambda *a, **kw: str(ready))
    monkeypatch.setattr(voice, 'WhisperModel', construct)
    monkeypatch.setattr(voice, 'open_input_stream', fail_input)
    try:
        listener.run()
        window.append_log(capsys.readouterr().out)
        assert loading == ['🎤 Preparing speech recognition',
                           'Model files ready · loading into memory and warming up', '%p%']
        assert 'Owned microphone cannot open' in window.log_display.toPlainText()
        assert window.download_bar.format() == 'Interrupted'
    finally:
        window.close()


@pytest.mark.parametrize('message', [
    '❌ Voice listening unavailable because audio processing could not load.',
    '❌ Audio system not available - sounddevice failed to load',
    '❌ No microphone found. Please connect a microphone.',
    '❌ Audio system error: Owned PortAudio device query failed',
    '❌ Selected microphone not found. Choose an available input in Settings.',
    '❌ System default microphone unavailable. Choose an available input in Jarvis Settings.',
    '❌ Microphone permission check failed: Owned recording device failed',
    '❌ Microphone startup check failed: Owned recording device failed',
    '❌ MLX Whisper not available. Install with: pip install mlx-whisper',
    '❌ faster-whisper not available. Install with: pip install faster-whisper',
    '❌ Speech recognition unavailable because faster-whisper could not load.',
    '❌ Daemon runtime error: Owned model loader failed',
    '❌ Daemon setup error: Owned setup failed',
    '⏸️ Daemon interrupted',
    '⏸️ Jarvis daemon stopped',
])
def test_terminal_voice_messages_end_an_active_progress_wait(qapp, message):
    from desktop_app.app import LogViewerWindow

    window = LogViewerWindow()
    try:
        window.append_log('weights.npz: 40%|xxxx| 4M/10M [00:04<00:06, 1MB/s]\n')
        window.append_log(f'⚠️ Retry diagnostic includes {message}\n')
        assert window.download_bar.format() == '%p%'
        assert window._progress_timer.isActive()
        window.append_log(f'  {message}\n')
        assert not window.download_card.isHidden()
        assert window.download_bar.format() == 'Interrupted'
        assert not window._progress_timer.isActive()
        assert message in window.log_display.toPlainText()
    finally:
        window.close()


@pytest.mark.parametrize('needs_preparation', [False, True])
def test_live_cpu_recovery_does_not_restart_startup_progress(
        qapp, monkeypatch, capsys, tmp_path, needs_preparation):
    from types import SimpleNamespace
    import numpy as np
    from desktop_app.app import LogViewerWindow
    from jarvis.listening import listener as voice, model_download
    from test_whisper_runtime_recovery import listener_with_model, successful_decode

    def broken_decode(*args, **kwargs):
        raise RuntimeError('CUDA failed with error invalid device ordinal')

    def prepare_model(name):
        if needs_preparation:
            print('  📥 Checking Whisper model files (first run may download a large model)...')
        return str(tmp_path)

    listener = listener_with_model(monkeypatch, 'cuda', broken_decode)
    monkeypatch.setattr(model_download, 'prepare_faster_whisper_model', prepare_model)
    monkeypatch.setattr(voice, 'WhisperModel', lambda *a, **kw: SimpleNamespace(
        model=SimpleNamespace(device='cpu'), transcribe=successful_decode,
    ))

    window = LogViewerWindow()
    try:
        window.append_log('🎙️  Listening! Try:\n')
        assert listener._transcribe_audio(np.zeros(16000)) == ('hello Jarvis', 'en', ())
        window.append_log(capsys.readouterr().out)
        assert '(runtime recovery)' in window.log_display.toPlainText()
        assert window.download_card.isHidden()
        assert not window._progress_timer.isActive()

        window.append_log('🚀 Jarvis daemon started\n')
        window.append_log("     🎤 Loading Whisper 'small' (device=cpu, compute=int8)...\n")
        assert not window.download_card.isHidden()
        assert window.download_title.text() == '🎤 Preparing speech recognition'
    finally:
        window.close()


def test_issue_preview_preserves_unknown_interrupted_progress(qapp, monkeypatch):
    from desktop_app.app import LogViewerWindow
    from desktop_app.issue_report import IssueReportDialog

    window = LogViewerWindow()
    reviewed = []

    def inspect_preview(dialog):
        dialog.problem_input.setPlainText('Owned model loading failed')
        dialog.review_button.click()
        dialog.details_button.click()
        reviewed.append(dialog.technical_preview.toPlainText())
        dialog.reject()

    monkeypatch.setattr(IssueReportDialog, 'exec', inspect_preview)
    try:
        window.append_log('🎤 Loading Whisper into memory and warming up speech recognition...\n')
        window.append_log('❌ Failed to initialise MLX Whisper: Owned startup failure\n')
        window._report_issue()
        assert 'Interrupted · Model files ready' in reviewed[0]
        snapshot = next(line for line in reviewed[0].splitlines()
                        if line.startswith('🎤 Preparing speech recognition:'))
        assert '%' not in snapshot
    finally:
        window.close()
