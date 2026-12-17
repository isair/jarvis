"""Canonical LLM reply fixtures shared by reply-engine tests."""

from jarvis.llm import ChatMessage, ChatResponse, ChatToolCall


def assistant_response(
    content=None,
    *,
    role="assistant",
    tool_calls=(),
    thinking=None,
    reasoning=None,
    incomplete=False,
    finish_reason=None,
):
    calls = tuple(
        call if isinstance(call, ChatToolCall) else ChatToolCall.from_message(call)
        for call in (tool_calls or ())
    )
    return ChatResponse(
        message=ChatMessage(
            role=role,
            content=content,
            tool_calls=calls,
            thinking=thinking,
            reasoning=reasoning,
        ),
        finish_reason=finish_reason,
        incomplete=incomplete,
    )
