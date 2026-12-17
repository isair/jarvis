"""Provider-agnostic LLM backend interface.

Ollama and OpenAI-compatible local servers implement this ABC.
Production callers obtain an instance via
``jarvis.llm.get_llm_backend(settings)`` and never construct backends
directly so the chosen runtime can swap based on user config.

The method signatures intentionally mirror the function-style helpers
(``call_llm_direct``, ``call_llm_streaming``, ``chat_with_messages``)
so the two styles are interchangeable: each helper takes ``base_url``
plus the same args and forwards to the matching backend method.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ChatToolCall:
    """A tool request in Jarvis' provider-neutral conversation contract."""

    call_id: Any = None
    name: Any = None
    arguments: Any = None

    @classmethod
    def from_message(cls, value: Any) -> "ChatToolCall":
        if not isinstance(value, dict):
            return cls()
        function = value.get("function")
        if not isinstance(function, dict):
            function = {}
        return cls(
            call_id=value.get("id"),
            name=function.get("name"),
            arguments=function.get("arguments", {}),
        )

    def to_history_dict(self) -> Dict[str, Any]:
        """Serialise a recognised call for the existing dialogue history."""
        return {
            "id": self.call_id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(frozen=True)
class ChatMessage:
    """Normalised assistant message returned by an LLM backend."""

    role: str = "assistant"
    content: Any = None
    tool_calls: Tuple[ChatToolCall, ...] = ()
    thinking: Any = None
    reasoning: Any = None

    @classmethod
    def from_mapping(cls, value: Dict[str, Any]) -> "ChatMessage":
        calls = value.get("tool_calls")
        return cls(
            role=value.get("role", "assistant"),
            content=value.get("content"),
            tool_calls=tuple(
                ChatToolCall.from_message(call)
                for call in calls
            ) if isinstance(calls, list) else (),
            thinking=value.get("thinking", value.get("reasoning_content")),
            reasoning=value.get("reasoning_content"),
        )

    def to_history_message(self) -> Dict[str, Any]:
        """Return the serialisable assistant row used by dialogue history."""
        message: Dict[str, Any] = {"role": self.role, "content": self.content}
        if self.thinking:
            message["thinking"] = self.thinking
        if self.tool_calls:
            message["tool_calls"] = [call.to_history_dict() for call in self.tool_calls]
        return message


@dataclass(frozen=True)
class ChatResponse:
    """Provider-neutral result of a non-streaming chat completion."""

    message: ChatMessage
    finish_reason: Optional[str] = None
    incomplete: bool = False

    @classmethod
    def from_normalised_data(cls, data: Any) -> Optional["ChatResponse"]:
        """Build the internal contract from a backend-normalised response."""
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict):
            return None
        raw_message = data.get("message")
        if not isinstance(raw_message, dict):
            return None
        finish_reason = None
        choices = data.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            candidate = choices[0].get("finish_reason")
            if isinstance(candidate, str):
                finish_reason = candidate
        return cls(
            message=ChatMessage.from_mapping(raw_message),
            finish_reason=finish_reason,
            incomplete=response_is_incomplete(data),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-safe common representation for diagnostics."""
        message = self.message.to_history_message()
        if self.message.reasoning:
            message["reasoning_content"] = self.message.reasoning
        result: Dict[str, Any] = {"message": message}
        if self.finish_reason is not None:
            result["finish_reason"] = self.finish_reason
        return result


# Fields allowed per message ``role`` in the OpenAI Chat Completions schema.
# Any field outside this set (e.g. engine-internal annotations like
# ``tool_name``, ``tool_failed``, ``_is_context_injected``) MUST be
# stripped before the message reaches the wire, because strict servers
# (llama.cpp, vLLM, etc.) reject unknown fields with 400.
_ALLOWED_FIELDS_BY_ROLE: Dict[str, set[str]] = {
    "system": {"role", "content", "name"},
    "user": {"role", "content", "name"},
    "assistant": {"role", "content", "tool_calls", "name", "reasoning_content"},
    "tool": {"role", "tool_call_id", "content"},
}


def strip_nonstandard_message_fields(
    messages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Return a new list of messages with fields not in the OpenAI Chat
    Completions schema removed.

    The reply engine annotates some messages with internal fields it
    uses for duplicate detection and carry-over logic (``tool_name``,
    ``tool_failed`` on tool messages, ``_is_context_injected`` on
    system messages).  These must be stripped before the payload is
    serialised because strict servers (e.g. llama.cpp serving Gemma-4)
    reject unknown fields with a 400 ``Invalid 'messages'`` error.

    Each message retains only the fields allowed for its ``role``;
    messages whose role is not in the known set are returned as-is
    (empty dict fallback) so future roles (``developer``, ``function``)
    are not silently dropped.
    """
    allowed = _ALLOWED_FIELDS_BY_ROLE.get
    cleaned: List[Dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "")
        fields = allowed(role)
        if fields is not None:
            cleaned.append({k: v for k, v in msg.items() if k in fields})
        else:
            # Unknown role — keep all fields rather than risk dropping
            # functionality the caller depends on.
            cleaned.append(dict(msg))
    return cleaned


def response_is_incomplete(data: Dict[str, Any]) -> bool:
    """Recognise explicit generation limits and unfinished server responses."""
    if data.get("done") is False or data.get("done_reason") == "length":
        return True
    choices = data.get("choices")
    return bool(
        isinstance(choices, list) and choices
        and isinstance(choices[0], dict)
        and choices[0].get("finish_reason") == "length"
    )


class ToolsNotSupportedError(Exception):
    """Raised when a backend rejects the ``tools`` parameter.

    For Ollama this corresponds to the HTTP 400 the server returns when
    the loaded model does not declare native tool-calling support; the
    reply engine catches this and falls back to text-based tool calls
    in the same turn.
    """

    pass


class LLMBackend(ABC):
    """Common interface for local LLM runtimes.

    Implementations translate the provider-neutral conversation contract
    below into their native request and response formats. Shared callers
    exchange :class:`ChatMessage`, :class:`ChatToolCall` and
    :class:`ChatResponse` values rather than provider wire objects.
    """

    @abstractmethod
    def direct(
        self,
        chat_model: str,
        system_prompt: str,
        user_content: str,
        timeout_sec: float = 10.0,
        thinking: bool = False,
        num_ctx: int = 4096,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Single-shot system+user prompt; returns the assistant text or
        ``None`` on timeout / error / empty response. Pass ``max_tokens``
        to cap the generation length — essential for small reasoning
        models that otherwise loop endlessly on classification tasks."""

    @abstractmethod
    def streaming(
        self,
        chat_model: str,
        system_prompt: str,
        user_content: str,
        on_token: Optional[Callable[[str], None]] = None,
        timeout_sec: float = 30.0,
        thinking: bool = False,
    ) -> Optional[str]:
        """Streaming variant; ``on_token`` is invoked once per chunk.
        Returns the concatenated full text, or ``None`` if no content
        was produced."""

    @abstractmethod
    def chat(
        self,
        chat_model: str,
        messages: List[Dict[str, Any]],
        timeout_sec: float = 30.0,
        extra_options: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        thinking: bool = False,
    ) -> Optional[ChatResponse]:
        """Send arbitrary conversation messages and return a normalised reply.

        Raises :class:`ToolsNotSupportedError` when the model rejects native
        tools so the caller can fall back to text-based tool calling.
        """

    @abstractmethod
    def embed(
        self,
        text: str,
        model: str,
        timeout_sec: float = 15.0,
    ) -> Optional[List[float]]:
        """Embed ``text`` with ``model``. Returns the float vector or
        ``None`` on error / unsupported. Backends without an embedding
        endpoint (e.g. some oMLX builds) may always return ``None`` —
        memory routing will then fall back per the embeddings config."""

    @abstractmethod
    def list_models(self, timeout_sec: float = 5.0) -> List[str]:
        """List the model names the runtime currently has loaded /
        available locally. Returns an empty list on error or when the
        runtime exposes no listing endpoint."""

    def warm_up(
        self,
        model: str,
        timeout_sec: float = 60.0,
        keep_alive: str = "30m",
    ) -> bool:
        """Page ``model`` into the runtime's resident memory ahead of the
        first real request. Default implementation is a no-op suitable for
        runtimes without per-call model unloading (OpenAI-compatible servers
        keep models warm at server load time). Backends that benefit from
        explicit warmup (e.g. Ollama, which unloads after ``keep_alive``)
        override to perform the runtime-specific ping."""
        return True
