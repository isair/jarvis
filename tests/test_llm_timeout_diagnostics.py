"""Timeout classification and honest startup diagnostics."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import requests
from urllib3.exceptions import ReadTimeoutError

from jarvis.llm import OpenAICompatibleBackend, OllamaBackend

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('backend_type', [OpenAICompatibleBackend, OllamaBackend])
@pytest.mark.parametrize('wrapped', [False, True])
def test_read_timeout_is_not_reported_as_connection_failure(backend_type, wrapped, capsys):
    error = requests.ReadTimeout('secret-host?token=secret')
    if wrapped:
        error = requests.ConnectionError(ReadTimeoutError(None, '/?token=secret', 'read timed out'))
    with patch('jarvis.llm.http.post', side_effect=error):
        result = backend_type('http://unused').chat('test', [], timeout_sec=6)
    assert result is None
    output = capsys.readouterr().out
    assert 'timed out' in output
    assert '6s' in output
    assert 'connection error' not in output
    assert 'secret' not in output


@pytest.mark.parametrize('backend_type', [OpenAICompatibleBackend, OllamaBackend])
def test_real_connection_failure_still_reaches_caller(backend_type, capsys):
    with patch('jarvis.llm.http.post', side_effect=requests.ConnectionError('token=secret')):
        with pytest.raises(requests.ConnectionError):
            backend_type('http://unused').chat('test', [])
    assert 'connection error' in capsys.readouterr().out


def test_warmup_report_is_skipped_for_single_model(capsys):
    from jarvis.listening.listener import VoiceListener
    listener = VoiceListener.__new__(VoiceListener)
    listener.cfg = SimpleNamespace(intent_judge_timeout_sec=7.5)
    listener._llm_warmup_results = {
        'chat': ('shared-model', True), 'judge': ('shared-model', True),
        'router': ('shared-model', True), 'embed': ('missing-embed', False),
    }
    listener._report_llm_warmup()
    output = capsys.readouterr().out
    assert 'warmup disabled' in output.lower()
    assert 'on demand' in output.lower()
    assert 'passed' not in output
    assert 'failed' not in output
    assert listener._llm_warmup_results == {}


def test_no_warmup_or_embedding_probe_runs(capsys):
    from jarvis.listening.listener import VoiceListener
    listener = VoiceListener.__new__(VoiceListener)
    listener.cfg = SimpleNamespace(
        llm_chat_model='same-name', embedding_model='same-name',
        fast_model='', tool_selection_strategy='keyword', low_power_mode=False,
    )
    listener._intent_judge = None
    with patch(
        'jarvis.listening.listener.get_embedding_backend'
    ) as mock_get_embed:
        threads = listener._start_llm_warmup()
    assert threads == []
    assert listener._llm_warmup_results == {}
    mock_get_embed.assert_not_called()


def test_wrapped_timeout_keeps_intent_judge_available():
    from jarvis.listening.intent_judge import IntentJudge
    from jarvis.listening.transcript_buffer import TranscriptSegment
    judge = IntentJudge()
    error = requests.ConnectionError(ReadTimeoutError(None, '/', 'slow body'))
    backend = OpenAICompatibleBackend('http://unused')
    with patch('jarvis.listening.intent_judge.get_llm_backend', return_value=backend), patch(
        'jarvis.llm.http.post', side_effect=error,
    ):
        assert judge.judge([TranscriptSegment('Jarvis, hello', 1000.0, 1001.0)]) is None
    assert judge.available is True


@pytest.mark.parametrize('backend_type', [OpenAICompatibleBackend, OllamaBackend])
def test_actual_response_body_timeout_is_classified(backend_type, capsys):
    """Headers arrive, then the body stalls: Requests wraps this read timeout."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    finished = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.send_response(200)
            self.send_header('Content-Length', '100')
            self.end_headers()
            self.wfile.flush()
            finished.wait(timeout=2)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        backend = backend_type(f'http://127.0.0.1:{server.server_port}')
        assert backend.chat('test', [], timeout_sec=0.1) is None
        output = capsys.readouterr().out
        assert 'timed out' in output
        assert 'connection error' not in output
    finally:
        finished.set()
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
