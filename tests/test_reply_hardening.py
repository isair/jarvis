"""Regression tests for reply generation, evidence and recovery paths."""

import dataclasses
from unittest.mock import patch

import pytest

from jarvis.reply import engine
from jarvis.system_prompt import SILENT_REPLY_GUIDANCE, build_system_prompt
from jarvis.tools.registry import (
    generate_tools_description,
    generate_tools_json_schema,
)
from jarvis.tools.types import ToolExecutionResult

pytestmark = pytest.mark.unit


def _tool_call(name, arguments=None):
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": arguments or {}},
    }


def _run(query, responses, *, plan, tools, max_turns=None, tool_result=None,
         db, dialogue_memory, mock_config):
    cfg = dataclasses.replace(
        mock_config,
        agentic_max_turns=max_turns or mock_config.agentic_max_turns,
    )
    calls = []
    counter = {"n": 0}

    def chat(**kwargs):
        calls.append(kwargs)
        counter["n"] += 1
        if isinstance(responses, Exception):
            raise responses
        if callable(responses) and not isinstance(responses, (list, tuple)):
            return responses()
        if isinstance(responses, (list, tuple)):
            return responses[min(counter["n"] - 1, len(responses) - 1)]
        return next(responses)

    tool_calls = []

    def run_tool(db, cfg, tool_name, tool_args, **kwargs):
        tool_calls.append((tool_name, tool_args))
        if tool_result is None:
            from jarvis.tools.types import ToolExecutionResult as Result
            return Result(success=True, reply_text="Tool result")
        return tool_result

    patches = (
        patch.object(engine, "chat_with_messages", side_effect=chat),
        patch.object(engine, "plan_query", return_value=plan),
        patch.object(engine, "select_tools", return_value=tools),
        patch.object(engine, "run_tool_with_retries", side_effect=run_tool),
        patch.object(
            engine, "extract_search_params_for_memory",
            return_value={"keywords": []},
        ),
    )
    for context in patches:
        context.start()
    try:
        reply = engine.run_reply_engine(
            db=db,
            cfg=cfg,
            tts=None,
            text=query,
            dialogue_memory=dialogue_memory,
            spoken_output=False,
        )
    finally:
        for context in reversed(patches):
            context.stop()
    return reply, calls, tool_calls


def test_malformed_model_output_gets_one_recovery_turn(
    mock_config, db, dialogue_memory
):
    reply, calls, _ = _run(
        "Was ist los?",
        [
            {"message": {"content": '{"tool_calls": '}},
            {"message": {"content": "Das war ein Test."}},
        ],
        plan=["Reply to the user."],
        tools=["stop"],
        db=db,
        dialogue_memory=dialogue_memory,
        mock_config=mock_config,
    )
    assert reply == "Das war ein Test."
    assert len(calls) >= 2
    assert any(
        "Model recovery" in message.get("content", "")
        for call in calls[1:]
        for message in call["messages"]
        if message.get("role") == "user"
    )


def test_failed_planned_tool_does_not_allow_hallucinated_answer(
    mock_config, db, dialogue_memory
):
    fabricated = "Es ist 15:40 Uhr."
    reply, _, tool_calls = _run(
        "Prepare the London details for tomorrow",
        iter([{"message": {"content": fabricated}}] * 6),
        plan=["getWeather"],
        tools=["getWeather", "stop"],
        tool_result=ToolExecutionResult(
            success=False,
            reply_text="Weather unavailable",
            error_message="Weather service unavailable",
        ),
        db=db,
        dialogue_memory=dialogue_memory,
        mock_config=mock_config,
    )
    assert tool_calls and tool_calls[0][0] == "getWeather"
    assert reply != fabricated
    assert "nicht ausführen" in reply


def test_repeated_planned_tool_is_blocked_before_second_execution(
    mock_config, db, dialogue_memory
):
    reply, _, tool_calls = _run(
        "Prepare the London details for tomorrow",
        [
            {"message": {"content": "", "tool_calls": [_tool_call("getWeather")]}},
            {"message": {"content": "Es ist 15:40 Uhr."}},
        ],
        plan=["getWeather"],
        tools=["getWeather", "stop"],
        db=db,
        dialogue_memory=dialogue_memory,
        mock_config=mock_config,
    )
    assert reply == "Es ist 15:40 Uhr."
    assert len(tool_calls) == 1
    assert tool_calls[0][0] == "getWeather"


def test_tool_query_gets_second_turn_with_configured_max_turns_one(
    mock_config, db, dialogue_memory
):
    reply, _, tool_calls = _run(
        "Prepare the London details for tomorrow",
        [{"message": {"content": "Es ist 15:40 Uhr."}}],
        plan=["getWeather"],
        tools=["getWeather", "stop"],
        max_turns=1,
        db=db,
        dialogue_memory=dialogue_memory,
        mock_config=mock_config,
    )
    assert reply == "Es ist 15:40 Uhr."
    assert tool_calls and tool_calls[0][0] == "getWeather"


def test_reply_only_turn_does_not_send_a_tool_schema(
    mock_config, db, dialogue_memory
):
    reply, calls, _ = _run(
        "Wie war dein Tag?",
        [{"message": {"content": "Ich war in der Stadt."}}],
        plan=["Reply to the user."],
        tools=["stop"],
        db=db,
        dialogue_memory=dialogue_memory,
        mock_config=mock_config,
    )
    assert reply == "Ich war in der Stadt."
    assert calls
    assert calls[0].get("extra_options") is None
    assert calls[0].get("tools") in (None, [])


def test_empty_tool_schema_is_actually_empty():
    # Regression: an explicit empty allow-list used to fall back to every
    # built-in tool, producing an invalid/oversized schema and HTTP 400.
    assert generate_tools_json_schema([]) == []
    description = generate_tools_description([])
    assert "webSearch" not in description
    assert "getWeather" not in description


def test_llm_timeout_recovers_once(mock_config, db, dialogue_memory):
    state = {"n": 0}

    def responses():
        state["n"] += 1
        if state["n"] == 1:
            raise TimeoutError("model timed out")
        return {"message": {"content": "Das war ein Timeout-Test."}}

    reply, calls, _ = _run(
        "Was ist los?",
        responses,
        plan=["Reply to the user."],
        tools=["stop"],
        db=db,
        dialogue_memory=dialogue_memory,
        mock_config=mock_config,
    )
    assert reply == "Das war ein Timeout-Test."
    assert len(calls) >= 2


def test_system_prompt_and_silent_guidance_default_to_german():
    prompt = build_system_prompt("Jarvis").lower()
    assert "reply in german by default" in prompt
    assert "never answer in english merely because this" in prompt
    assert "default language is german" in SILENT_REPLY_GUIDANCE.lower()