"""HTTP 400 diagnostics/fallbacks, intent-judge fallback and STT parameters."""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from jarvis.llm.backend import ContextOverflowError, ToolsNotSupportedError
from jarvis.llm.openai_compatible import OpenAICompatibleBackend
from jarvis.listening.intent_judge import IntentJudge, IntentJudgeConfig
from jarvis.listening import listener as listener_mod
from jarvis.reply import engine

pytestmark = pytest.mark.unit

API_KEY = "sk-lm-SECRET-TOKEN"
PRIVATE_MARKER = "PRIVATE-CONTENT"


class _Server:
    mode = "ok"
    requests = []

    def __init__(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", 0))
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except Exception:
                    body = {}
                outer.requests.append(body)
                mode = outer.mode
                if mode == "response_format_400":
                    if "response_format" in body:
                        self._json(400, {"error": {"message": (
                            f"Unsupported response_format for key {API_KEY}; "
                            "see server log"
                        )}})
                    else:
                        self._json(200, {"choices": [{
                            "message": {"content": "Das ist eine Antwort."},
                        }]})
                elif mode == "warmup":
                    if body.get("max_tokens") == 1:
                        self._json(400, {"error": {"message": (
                            "max_tokens=1 is not supported by this model"
                        )}})
                    else:
                        self._json(200, {"choices": [{
                            "message": {"content": "pong"},
                        }]})
                elif mode == "tools_400":
                    if body.get("tools"):
                        self._json(400, {"error": {"message": (
                            f"tool calling not enabled for key {API_KEY}"
                        )}})
                    else:
                        self._json(200, {"choices": [{
                            "message": {"content": "ok"},
                        }]})
                elif mode == "empty":
                    self._json(200, {"choices": [{"message": {"content": ""}}]})
                elif mode == "context_400":
                    self._json(400, {"error": {"message": (
                        "This model's maximum context length is 8192 tokens; "
                        "the request requested 9294 tokens"
                    ), "type": "invalid_request_error"}})
                elif mode == "plain_400":
                    self._json(400, {"error": {"message": (
                        f"tool calling not enabled for key {API_KEY}"
                    ), "type": "invalid_request_error"}})
                elif mode == "nonjson_400":
                    payload = f"{PRIVATE_MARKER} server detail".encode()
                    self.send_response(400)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    self._json(200, {"choices": [{
                        "message": {"content": "ok"},
                    }]})

            def _json(self, status, payload):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, fmt, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


@pytest.fixture
def llm_server():
    server = _Server()
    _Server.mode = "ok"
    _Server.requests = []
    try:
        yield server
    finally:
        server.stop()


def _backend(server):
    return OpenAICompatibleBackend(server.base, api_key=API_KEY)


def test_400_structured_output_falls_back_and_logs_sanitized_reason(
    llm_server, capsys, monkeypatch
):
    monkeypatch.setenv("JARVIS_LLM_LOG_ERROR_BODY", "1")
    llm_server.mode = "response_format_400"
    backend = _backend(llm_server)
    result = backend.chat(
        "test-model",
        [{"role": "user", "content": "Hallo"}],
        timeout_sec=5,
        extra_options={"response_schema": {"type": "object"}},
        tools=None,
    )
    assert result is not None
    assert result["message"]["content"] == "Das ist eine Antwort."
    assert len(llm_server.requests) == 2
    assert "response_format" in llm_server.requests[0]
    assert "response_format" not in llm_server.requests[1]

    out = capsys.readouterr().out
    assert "HTTP 400" in out
    assert "<redacted>" in out
    assert API_KEY not in out
    assert PRIVATE_MARKER not in out


def test_non_json_400_body_is_not_echoed(llm_server, capsys):
    llm_server.mode = "nonjson_400"
    backend = _backend(llm_server)
    result = backend.chat(
        "test-model",
        [{"role": "user", "content": "Hallo"}],
        timeout_sec=5,
    )
    assert result is None
    out = capsys.readouterr().out
    assert "HTTP 400" in out
    assert "non-JSON error body" in out
    assert PRIVATE_MARKER not in out
    assert API_KEY not in out


def test_warmup_retries_without_max_tokens(llm_server):
    llm_server.mode = "warmup"
    backend = _backend(llm_server)
    assert backend.warm_up("test-model", timeout_sec=5) is True
    assert llm_server.requests
    assert llm_server.requests[0].get("max_tokens") == 1
    assert "max_tokens" not in llm_server.requests[-1]


def test_native_tools_400_raises_tools_not_supported_with_sanitized_detail(
    llm_server, capsys
):
    llm_server.mode = "tools_400"
    backend = _backend(llm_server)
    with pytest.raises(ToolsNotSupportedError) as excinfo:
        backend.chat(
            "test-model",
            [{"role": "user", "content": "Hallo"}],
            timeout_sec=5,
            tools=[{"type": "function", "function": {"name": "ping", "parameters": {}}}],
        )
    message = str(excinfo.value)
    assert "native tools" in message
    assert API_KEY not in message
    assert PRIVATE_MARKER not in message
    assert API_KEY not in capsys.readouterr().out


def test_intent_judge_does_not_fall_back_to_chat_model(monkeypatch):
    class FakeBackend:
        def __init__(self):
            self.calls = []

        def chat(self, model, messages, **kwargs):
            self.calls.append(model)
            if model == "fast-model":
                return None
            return {"message": {"content": (
                '{"directed": true, "stop": false, "confidence": "high", '
                '"reasoning": "addressed"}'
            )}}

    fake = FakeBackend()
    monkeypatch.setattr(
        "jarvis.listening.intent_judge.get_llm_backend", lambda cfg: fake
    )
    monkeypatch.setattr(
        "jarvis.listening.intent_judge.resolve_model",
        lambda cfg, tier: "chat-model" if str(tier).endswith("CHAT") else "fast-model",
    )
    judge = IntentJudge(
        IntentJudgeConfig(model="fast-model", cfg=object(), timeout_sec=5)
    )
    segment = SimpleNamespace(
        text="Hallo, was kannst du für mich tun?",
        processed=True,
        start_time=0.0,
        end_time=1.0,
        is_during_tts=False,
    )
    result = judge.judge(
        [segment],
        in_hot_window=True,
        current_text=segment.text,
    )
    # No second-model fallback: a failed judge call stays failed.
    assert result is None
    assert fake.calls == ["fast-model"]


def test_whisper_cpu_threads_and_decoding_options():
    cfg = SimpleNamespace(
        whisper_cpu_threads=0,
        whisper_beam_size=1,
        whisper_vad_filter=False,
        whisper_no_speech_threshold=0.5,
        whisper_device="cpu",
    )
    expected = max(1, min(4, os.cpu_count() or 4))
    assert listener_mod._whisper_cpu_threads(cfg) == expected
    kwargs = listener_mod._whisper_transcribe_kwargs(cfg, cpu_mode=True)
    assert kwargs["language"] == "de"
    assert kwargs["beam_size"] == 1
    assert kwargs["vad_filter"] is False
    assert kwargs["without_timestamps"] is True

    explicit = SimpleNamespace(
        whisper_cpu_threads=6,
        whisper_beam_size=5,
        whisper_vad_filter=True,
        whisper_no_speech_threshold=0.5,
        whisper_device="cpu",
    )
    assert listener_mod._whisper_cpu_threads(explicit) == 6
    kwargs = listener_mod._whisper_transcribe_kwargs(explicit, cpu_mode=True)
    assert kwargs["beam_size"] == 5
    assert kwargs["vad_filter"] is True


def test_silent_english_reply_is_translated_to_german(
    mock_config, db, dialogue_memory
):
    responses = iter([{"message": {"content": "This is a short circuit."}}])

    def chat(**kwargs):
        return next(responses)

    with patch.object(engine, "chat_with_messages", side_effect=chat), \
         patch.object(engine, "plan_query", return_value=["Reply to the user."]), \
         patch.object(engine, "select_tools", return_value=["stop"]), \
         patch.object(
             engine, "extract_search_params_for_memory",
             return_value={"keywords": []},
         ), \
         patch.object(
             engine, "render_german_speech",
             return_value="Das ist ein Kurzschluss.",
         ) as render:
        reply = engine.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="Erkläre mir Kurzschluss",
            dialogue_memory=dialogue_memory,
            spoken_output=False,
        )
    assert reply == "Das ist ein Kurzschluss."
    render.assert_called_once()

def test_normal_text_request_is_minimal(llm_server):
    llm_server.mode = "ok"
    backend = _backend(llm_server)
    result = backend.chat(
        "test-model",
        [{"role": "user", "content": "Hallo"}],
        timeout_sec=5,
    )
    assert result is not None
    assert result["message"]["content"] == "ok"
    assert len(llm_server.requests) == 1
    assert set(llm_server.requests[0]) == {"model", "messages", "stream", "chat_template_kwargs"}


def test_unsupported_options_are_not_sent(llm_server):
    llm_server.mode = "ok"
    backend = _backend(llm_server)
    result = backend.chat(
        "test-model",
        [{"role": "user", "content": "Hallo"}],
        timeout_sec=5,
        extra_options={
            "num_ctx": 4096,
            "num_predict": 16,
            "keep_alive": "30m",
            "think": True,
            "tool_choice": "auto",
            "temperature": 0.0,
        },
    )
    assert result is not None
    payload = llm_server.requests[0]
    assert "num_ctx" not in payload
    assert "num_predict" not in payload
    assert "keep_alive" not in payload
    assert "think" not in payload
    assert "tool_choice" not in payload
    assert payload["temperature"] == 0.0


def test_400_without_tools_or_schema_does_not_retry_or_fabricate(
    llm_server, capsys
):
    llm_server.mode = "plain_400"
    backend = _backend(llm_server)
    result = backend.chat(
        "test-model",
        [{"role": "user", "content": "Hallo"}],
        timeout_sec=5,
    )
    assert result is None
    assert len(llm_server.requests) == 1
    out = capsys.readouterr().out
    assert "HTTP 400" in out
    assert "tool calling not enabled" in out
    assert API_KEY not in out
    assert PRIVATE_MARKER not in out


def test_structured_output_400_marks_capability_and_omits_it_later(
    llm_server, capsys
):
    llm_server.mode = "response_format_400"
    backend = _backend(llm_server)
    first = backend.chat(
        "test-model",
        [{"role": "user", "content": "Hallo"}],
        timeout_sec=5,
        extra_options={"response_schema": {"type": "object"}},
        tools=None,
    )
    assert first is not None
    assert first["message"]["content"] == "Das ist eine Antwort."
    assert len(llm_server.requests) == 2
    assert "response_format" not in llm_server.requests[1]

    second = backend.chat(
        "test-model",
        [{"role": "user", "content": "Nochmal"}],
        timeout_sec=5,
        extra_options={"response_schema": {"type": "object"}},
        tools=None,
    )
    assert second is not None
    assert len(llm_server.requests) == 3
    assert "response_format" not in llm_server.requests[2]


def test_native_tools_400_marks_capability_and_next_request_omits_tools(
    llm_server, capsys
):
    llm_server.mode = "tools_400"
    backend = _backend(llm_server)
    with pytest.raises(ToolsNotSupportedError):
        backend.chat(
            "test-model",
            [{"role": "user", "content": "Hallo"}],
            timeout_sec=5,
            tools=[{"type": "function", "function": {"name": "ping", "parameters": {}}}],
        )
    assert len(llm_server.requests) == 1
    assert "tools" in llm_server.requests[0]

    result = backend.chat(
        "test-model",
        [{"role": "user", "content": "Hallo"}],
        timeout_sec=5,
        tools=[{"type": "function", "function": {"name": "ping", "parameters": {}}}],
    )
    assert result is not None
    assert result["message"]["content"] == "ok"
    assert len(llm_server.requests) == 2
    assert "tools" not in llm_server.requests[1]


def test_empty_response_returns_none_instead_of_fabricating(llm_server, capsys):
    llm_server.mode = "empty"
    backend = _backend(llm_server)
    result = backend.chat(
        "test-model",
        [{"role": "user", "content": "Hallo"}],
        timeout_sec=5,
    )
    assert result is None

def test_context_overflow_raises_without_retry(llm_server, capsys):
    llm_server.mode = "context_400"
    backend = _backend(llm_server)
    with pytest.raises(ContextOverflowError):
        backend.chat(
            "test-model",
            [{"role": "user", "content": "x" * 40000}],
            timeout_sec=5,
        )
    assert len(llm_server.requests) == 1
    out = capsys.readouterr().out
    assert "HTTP 400" in out or "context" in out.lower()
    assert API_KEY not in out
    assert PRIVATE_MARKER not in out
