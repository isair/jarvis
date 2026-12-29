"""Engine + planner integration tests.

Covers the direct-exec path end-to-end: when the planner emits a
multi-step plan and the model is SMALL (text_tools), the engine must
resolve each planned step to a concrete tool call without invoking the
chat model for intermediate turns, then call the chat model once for the
final synthesis.

Unlike `tests/test_planner.py`, these tests exercise the engine wiring:
system-message composition, direct-exec tool dispatch, progress-nudge
injection into the tool-result messages.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def _disable_deterministic_hints(monkeypatch):
    # These tests exercise planner/router/execution logic. The deterministic
    # weather/time/web hints have their own tests and must not bypass them.
    from jarvis.reply import engine as engine_mod
    monkeypatch.setattr(engine_mod, "suggest_tool", lambda *a, **k: None)
    monkeypatch.setattr(engine_mod, "suggest_web_search", lambda *a, **k: None)
    monkeypatch.setattr(
        "jarvis.listening.intent_router.route_deterministic",
        lambda *a, **k: None,
    )

pytestmark = pytest.mark.unit


def _make_tool_name_msg(name: str) -> dict:
    """Return a message dict that looks like a tool-result message from a prior query."""
    return {"role": "user", "content": f"[Tool result: {name}] some result", "tool_name": name}


def _assistant_content(text: str):
    return {"message": {"role": "assistant", "content": text}}


def test_plan_injects_action_plan_block_into_system_message(
    mock_config, db, dialogue_memory
):
    from jarvis.reply import engine as engine_mod
    from jarvis.tools.types import ToolExecutionResult

    mock_config.ollama_chat_model = "gpt-oss:20b"  # LARGE → native tools, no direct-exec

    mock_config.llm_chat_model = "gpt-oss:20b"  # LARGE → native tools, no direct-exec

    captured_system_messages: list[str] = []

    def fake_chat(*args, **kwargs):
        msgs = kwargs.get("messages") or (args[2] if len(args) > 2 else [])
        for m in msgs:
            if m.get("role") == "system":
                captured_system_messages.append(m.get("content", ""))
                break
        return _assistant_content("All done.")

    def fake_tool_runner(*args, **kwargs):
        return ToolExecutionResult(success=True, reply_text="ok", error_message=None)

    plan = [
        "webSearch query='director of Possessor 2020'",
        "webSearch query='films by <director name from step 1>'",
        "Reply to the user with the combined findings.",
    ]

    with patch.object(engine_mod, "run_tool_with_retries", side_effect=fake_tool_runner), \
         patch.object(engine_mod, "chat_with_messages", side_effect=fake_chat), \
         patch.object(engine_mod, "select_tools", return_value=["webSearch", "stop"]), \
         patch.object(
             engine_mod,
             "extract_search_params_for_memory",
             return_value={"keywords": []},
         ), \
         patch.object(engine_mod, "plan_query", return_value=plan):
        engine_mod.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="what films did the director of Possessor make?",
            dialogue_memory=dialogue_memory,
        )

    assert captured_system_messages, "chat model should have been called at least once"
    assert "ACTION PLAN" in captured_system_messages[0], (
        "Planner output must be visible to the chat model in the initial system message"
    )
    for step in plan:
        assert step in captured_system_messages[0], (
            f"Plan step not found in system message: {step!r}"
        )


def test_small_model_direct_execs_planned_tools_without_chat_llm(
    mock_config, db, dialogue_memory
):
    """SMALL model + multi-step plan → engine runs each tool via the
    plan step-resolver, skipping chat_with_messages until the final
    synthesis turn."""
    from jarvis.reply import engine as engine_mod
    from jarvis.tools.types import ToolExecutionResult

    mock_config.ollama_chat_model = "gemma4:e2b"  # SMALL → use_text_tools

    mock_config.llm_chat_model = "gemma4:e2b"  # SMALL → use_text_tools

    chat_call_count = [0]

    def fake_chat(*args, **kwargs):
        chat_call_count[0] += 1
        return _assistant_content("Paul Hardiman directed Possessor and later made X and Y.")

    invoked_tools: list[tuple[str, dict]] = []

    def fake_tool_runner(db, cfg, tool_name, tool_args, **kwargs):
        invoked_tools.append((tool_name, dict(tool_args or {})))
        if len(invoked_tools) == 1:
            return ToolExecutionResult(
                success=True, reply_text="Possessor (2020) directed by Brandon Cronenberg.",
                error_message=None,
            )
        return ToolExecutionResult(
            success=True,
            reply_text="Films by Brandon Cronenberg: Antiviral (2012), Possessor (2020), Infinity Pool (2023).",
            error_message=None,
        )

    plan = [
        "webSearch query='Possessor 2020 director'",
        "webSearch query='films directed by <director name from step 1>'",
        "Reply to the user with the combined findings.",
    ]

    # Step resolver returns concrete tool calls for each planned step,
    # then `null` for the synthesis step (handled by engine as no-op).
    resolved_calls = iter([
        ("webSearch", {"query": "Possessor 2020 director"}),
        ("webSearch", {"query": "films directed by Brandon Cronenberg"}),
    ])

    def fake_resolve(*args, **kwargs):
        try:
            return next(resolved_calls)
        except StopIteration:
            return None

    with patch.object(engine_mod, "run_tool_with_retries", side_effect=fake_tool_runner), \
         patch.object(engine_mod, "chat_with_messages", side_effect=fake_chat), \
         patch.object(engine_mod, "select_tools", return_value=["webSearch", "stop"]), \
         patch.object(
             engine_mod,
             "extract_search_params_for_memory",
             return_value={"keywords": []},
         ), \
         patch.object(engine_mod, "plan_query", return_value=plan), \
         patch.object(engine_mod, "_resolve_plan_step", side_effect=fake_resolve):
        engine_mod.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="what films did the director of Possessor make?",
            dialogue_memory=dialogue_memory,
        )

    tool_names = [n for n, _ in invoked_tools]
    assert tool_names == ["webSearch", "webSearch"], (
        f"Both plan tool steps should be direct-executed in order; got {tool_names}"
    )
    assert invoked_tools[1][1]["query"] == "films directed by Brandon Cronenberg", (
        "Second direct-exec must substitute the placeholder with a concrete entity"
    )
    # The chat model runs only for the final synthesis turn, not for
    # intermediate steps that were already direct-executed.
    assert chat_call_count[0] == 1, (
        f"Chat model should only fire for the final synthesis turn; "
        f"called {chat_call_count[0]}×"
    )


def test_empty_plan_falls_through_to_existing_behaviour(
    mock_config, db, dialogue_memory
):
    """Planner returning [] must not change engine behaviour."""
    from jarvis.reply import engine as engine_mod
    from jarvis.tools.types import ToolExecutionResult

    mock_config.ollama_chat_model = "gemma4:e2b"

    mock_config.llm_chat_model = "gemma4:e2b"

    captured_system_messages: list[str] = []

    def fake_chat(*args, **kwargs):
        msgs = kwargs.get("messages") or (args[2] if len(args) > 2 else [])
        for m in msgs:
            if m.get("role") == "system":
                captured_system_messages.append(m.get("content", ""))
                break
        return _assistant_content("Hi!")

    with patch.object(
        engine_mod,
        "run_tool_with_retries",
        return_value=ToolExecutionResult(success=True, reply_text="ok", error_message=None),
    ), \
         patch.object(engine_mod, "chat_with_messages", side_effect=fake_chat), \
         patch.object(engine_mod, "select_tools", return_value=["stop"]), \
         patch.object(
             engine_mod,
             "extract_search_params_for_memory",
             return_value={"keywords": []},
         ), \
         patch.object(engine_mod, "plan_query", return_value=[]):
        engine_mod.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="hello",
            dialogue_memory=dialogue_memory,
        )

    assert captured_system_messages
    assert "ACTION PLAN" not in captured_system_messages[0], (
        "Empty plan must NOT inject an ACTION PLAN block"
    )


@pytest.mark.parametrize("resolution", ["missing", "error", "disallowed", "stop"])
def test_resolver_failure_on_tool_step_falls_back_to_chat(
    mock_config, db, dialogue_memory, resolution
):
    """Unavailable resolution hands unfinished decisions to the reply model."""
    from jarvis.reply import engine as engine_mod
    from jarvis.tools.types import ToolExecutionResult

    mock_config.ollama_chat_model = "gemma4:e2b"  # SMALL → use_text_tools

    mock_config.llm_chat_model = "gemma4:e2b"  # SMALL → use_text_tools

    chat_call_count = [0]

    def fake_chat(*args, **kwargs):
        chat_call_count[0] += 1
        system = kwargs['messages'][0]['content']
        assert "EXECUTION RECORD AT HAND-OFF" in system
        assert "Successful tool results for this request: []" in system
        assert "ACTION PLAN for this query" not in system
        # The reply model receives pending work, then chooses its own tool.
        if chat_call_count[0] == 1:
            return {
                "message": {
                    "role": "assistant",
                    "content": "tool_calls: [{\"id\": \"c1\", \"type\": \"function\", "
                               "\"function\": {\"name\": \"webSearch\", "
                               "\"arguments\": \"{\\\"search_query\\\": \\\"foo\\\"}\"}}]",
                }
            }
        return _assistant_content("Here is what I found.")

    invoked_tools: list[str] = []

    def fake_tool_runner(db, cfg, tool_name, tool_args, **kwargs):
        invoked_tools.append(tool_name)
        return ToolExecutionResult(success=True, reply_text="Result", error_message=None)

    plan = [
        "webSearch query='foo'",
        "Reply to the user with the combined findings.",
    ]

    def resolve(**kwargs):
        if resolution == "error":
            raise RuntimeError("Resolver unavailable")
        if resolution == "stop":
            return 'stop', {}
        return ("not_registered", {}) if resolution == "disallowed" else None

    with patch.object(engine_mod, "run_tool_with_retries", side_effect=fake_tool_runner), \
         patch.object(engine_mod, "chat_with_messages", side_effect=fake_chat), \
         patch.object(engine_mod, "select_tools", return_value=["webSearch", "stop"]), \
         patch.object(
             engine_mod,
             "extract_search_params_for_memory",
             return_value={"keywords": []},
         ), \
         patch.object(engine_mod, "plan_query", return_value=plan), \
         patch.object(engine_mod, "_resolve_plan_step", side_effect=resolve):
        engine_mod.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="search for foo and summarise",
            dialogue_memory=dialogue_memory,
        )

    assert chat_call_count[0] >= 1, (
        "Engine must call the chat model when the step resolver returns None"
    )
    assert "webSearch" in invoked_tools, (
        "Chat model's own tool call should still be dispatched after resolver failure"
    )
    assert 'stop' not in invoked_tools, 'A planned step cannot dismiss the conversation'


def test_paraphrased_plan_falls_back_to_tool_router(
    mock_config, db, dialogue_memory
):
    """Small models sometimes emit prose steps like "get the weather"
    instead of naming the tool. The plan is non-empty but references
    no known tool — the engine must fall back to `select_tools` so the
    chat model isn't left with only stop + toolSearchTool (and then
    hallucinate a tool name from priors)."""
    from jarvis.reply import engine as engine_mod
    from jarvis.tools.types import ToolExecutionResult

    mock_config.ollama_chat_model = "gpt-oss:20b"  # LARGE → native tools

    mock_config.llm_chat_model = "gpt-oss:20b"  # LARGE → native tools

    select_tools_called = [0]

    def fake_select_tools(*args, **kwargs):
        select_tools_called[0] += 1
        return ["getWeather", "stop"]

    def fake_chat(*args, **kwargs):
        return _assistant_content("Sunny.")

    def fake_tool_runner(*args, **kwargs):
        return ToolExecutionResult(success=True, reply_text="ok", error_message=None)

    plan = [
        "get the weather",  # paraphrased — no tool name
        "Reply to the user with the combined findings.",
    ]

    with patch.object(engine_mod, "run_tool_with_retries", side_effect=fake_tool_runner), \
         patch.object(engine_mod, "chat_with_messages", side_effect=fake_chat), \
         patch.object(engine_mod, "select_tools", side_effect=fake_select_tools), \
         patch.object(
             engine_mod,
             "extract_search_params_for_memory",
             return_value={"keywords": []},
         ), \
         patch.object(engine_mod, "plan_query", return_value=plan):
        engine_mod.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="how's the weather today?",
            dialogue_memory=dialogue_memory,
        )

    assert select_tools_called[0] == 1, (
        "Paraphrased plan with unresolved tool steps must fall back to select_tools"
    )


def test_paraphrased_plan_skips_direct_exec_for_small_models(
    mock_config, db, dialogue_memory
):
    """Under-specified plans (prose steps, no tool names) would otherwise
    force the step resolver LLM to guess arguments from vague step text
    (e.g. emitting location='Nowhere' for a plain "get the weather"
    step). Skip direct-exec entirely in that case — let the chat model
    handle the turn with the router-selected allow-list."""
    from jarvis.reply import engine as engine_mod
    from jarvis.tools.types import ToolExecutionResult

    mock_config.ollama_chat_model = "gemma4:e2b"  # SMALL → direct-exec path

    mock_config.llm_chat_model = "gemma4:e2b"  # SMALL → direct-exec path

    resolver_calls = [0]

    def fake_resolver(*args, **kwargs):
        resolver_calls[0] += 1
        return ("getWeather", {"location": "Nowhere"})

    def fake_chat(*args, **kwargs):
        return _assistant_content("Sunny.")

    def fake_tool_runner(*args, **kwargs):
        return ToolExecutionResult(success=True, reply_text="ok", error_message=None)

    plan = [
        "get the weather",  # paraphrased — no tool name
        "Reply to the user with the combined findings.",
    ]

    with patch.object(engine_mod, "run_tool_with_retries", side_effect=fake_tool_runner), \
         patch.object(engine_mod, "chat_with_messages", side_effect=fake_chat), \
         patch.object(engine_mod, "select_tools", return_value=["getWeather", "stop"]), \
         patch.object(
             engine_mod,
             "extract_search_params_for_memory",
             return_value={"keywords": []},
         ), \
         patch.object(engine_mod, "plan_query", return_value=plan), \
         patch.object(engine_mod, "_resolve_plan_step", side_effect=fake_resolver):
        engine_mod.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="how's the weather today?",
            dialogue_memory=dialogue_memory,
        )

    assert resolver_calls[0] == 0, (
        "Direct-exec resolver must not run when the plan is under-specified"
    )


def test_router_always_runs_and_plan_tools_are_unioned(
    mock_config, db, dialogue_memory
):
    """select_tools is the authoritative picker. When the planner picks
    tools, the names are unioned into the router's allow-list, not used
    to replace it. Small models often pick the most universal tool
    (webSearch) instead of a dedicated one (getWeather); the router is
    tuned for that classification and must remain authoritative."""
    from jarvis.reply import engine as engine_mod
    from jarvis.tools.types import ToolExecutionResult

    mock_config.ollama_chat_model = "gpt-oss:20b"

    mock_config.llm_chat_model = "gpt-oss:20b"

    router_calls = [0]
    captured_allow_lists: list[list[str]] = []

    def fake_select_tools(*args, **kwargs):
        router_calls[0] += 1
        # Router picks getWeather — the dedicated tool for this question.
        return ["getWeather", "stop"]

    def fake_chat(*args, **kwargs):
        # Grab the schema from kwargs/args to inspect the allow-list.
        schema = kwargs.get("tools") or []
        names = [s.get("function", {}).get("name") for s in schema if isinstance(s, dict)]
        captured_allow_lists.append([n for n in names if n])
        return _assistant_content("Sunny.")

    def fake_tool_runner(*args, **kwargs):
        return ToolExecutionResult(success=True, reply_text="ok", error_message=None)

    # Planner picks webSearch (the weaker, more universal choice).
    plan = [
        "webSearch query='weather in Hackney'",
        "Reply to the user with the combined findings.",
    ]

    with patch.object(engine_mod, "run_tool_with_retries", side_effect=fake_tool_runner), \
         patch.object(engine_mod, "chat_with_messages", side_effect=fake_chat), \
         patch.object(engine_mod, "select_tools", side_effect=fake_select_tools), \
         patch.object(
             engine_mod,
             "extract_search_params_for_memory",
             return_value={"keywords": []},
         ), \
         patch.object(engine_mod, "plan_query", return_value=plan):
        engine_mod.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="how's the weather here?",
            dialogue_memory=dialogue_memory,
        )

    assert router_calls[0] == 1, (
        "select_tools must always run, even when the planner picks tools"
    )
    assert captured_allow_lists, "chat model must have been called"
    exposed = captured_allow_lists[0]
    # Router's pick (authoritative, specific) is present …
    assert "getWeather" in exposed, (
        "Router's dedicated pick must be preserved in the allow-list"
    )
    # … and the planner's pick is unioned in, not dropped.
    assert "webSearch" in exposed, (
        "Planner's tool picks must be unioned into the allow-list"
    )


def test_direct_exec_fires_despite_prior_query_tool_carryover(
    mock_config, db, dialogue_memory
):
    """Tool results carried over from a PREVIOUS query must NOT be counted
    as 'already-executed steps of the current plan'.

    Regression: _tool_results_so_far counted all tool_name messages in the
    message list — including those from dialogue carryover — so a plan with
    one tool step appeared 'already done' whenever the prior turn used any
    tool, and direct-exec silently skipped the current query's tool call.
    The LLM then produced an empty reply → 'Sorry, I had trouble processing
    that'. This test verifies direct-exec fires correctly when carryover is
    present.
    """
    from jarvis.reply import engine as engine_mod
    from jarvis.tools.types import ToolExecutionResult

    mock_config.ollama_chat_model = "gemma4:e2b"  # SMALL → use_text_tools

    mock_config.llm_chat_model = "gemma4:e2b"  # SMALL → use_text_tools

    # Simulate a prior query that used a tool — this is what happens after the
    # "scientists similar to Einstein" query that ran webSearch successfully.
    # We need both a text message (so has_recent_messages() returns True) AND
    # a tool turn (the actual carryover messages that appear in messages list).
    dialogue_memory.add_message("user", "what scientists are similar to Einstein?")
    dialogue_memory.add_message("assistant", "Niels Bohr and Richard Feynman.")
    dialogue_memory.record_tool_turn([
        _make_tool_name_msg("webSearch"),
    ])

    invoked_tools: list[str] = []

    def fake_tool_runner(db, cfg, tool_name, tool_args, **kwargs):
        invoked_tools.append(tool_name)
        return ToolExecutionResult(
            success=True, reply_text="London: 17°C, overcast", error_message=None
        )

    def fake_chat(*args, **kwargs):
        return _assistant_content("Tomorrow in London will be overcast, 17°C.")

    def fake_resolve(*args, **kwargs):
        return ("getWeather", {"location": "London"})

    plan = [
        "getWeather location='London'",
        "Reply to the user with the combined findings.",
    ]

    with patch.object(engine_mod, "run_tool_with_retries", side_effect=fake_tool_runner), \
         patch.object(engine_mod, "chat_with_messages", side_effect=fake_chat), \
         patch.object(engine_mod, "select_tools", return_value=["getWeather", "stop"]), \
         patch.object(
             engine_mod,
             "extract_search_params_for_memory",
             return_value={"keywords": []},
         ), \
         patch.object(engine_mod, "plan_query", return_value=plan), \
         patch.object(engine_mod, "_resolve_plan_step", side_effect=fake_resolve):
        engine_mod.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="tell me about the weather tomorrow",
            dialogue_memory=dialogue_memory,
        )

    assert "getWeather" in invoked_tools, (
        "direct-exec must fire for the current plan's getWeather step even when "
        "prior-query tool results are present in dialogue carryover"
    )


# ---------------------------------------------------------------------------
# Planner fast-path skip: when the tool router returns no real tools and
# the query is short, the engine skips the planner CHAT-tier LLM call and
# uses a reply-only plan.  See engine.py _skip_planner block.
# ---------------------------------------------------------------------------


def test_planner_skipped_when_router_returns_no_tools_and_query_is_short(
    mock_config, db, dialogue_memory
):
    """Router returns only ['stop'] → planner skipped for short query."""
    from jarvis.reply import engine as engine_mod
    from jarvis.tools.types import ToolExecutionResult

    mock_config.ollama_chat_model = "gpt-oss:20b"
    mock_config.llm_chat_model = "gpt-oss:20b"

    plan_query_calls = []

    def fake_plan_query(*args, **kwargs):
        plan_query_calls.append(1)
        return ["Reply to the user."]

    def fake_chat(*args, **kwargs):
        return {"message": {"role": "assistant", "content": "Hi there!"}}

    # The extractor should NOT be called — the reply-only plan skips
    # memory enrichment.
    extractor_calls = []

    def fake_extractor(*args, **kwargs):
        extractor_calls.append(1)
        return {"keywords": []}

    with patch.object(engine_mod, "chat_with_messages", side_effect=fake_chat), \
         patch.object(engine_mod, "select_tools", return_value=["stop"]), \
         patch.object(engine_mod, "extract_search_params_for_memory",
                       side_effect=fake_extractor), \
         patch.object(engine_mod, "plan_query", side_effect=fake_plan_query):
        engine_mod.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="hello",
            dialogue_memory=dialogue_memory,
        )

    assert len(plan_query_calls) == 0, (
        f"plan_query should NOT be called when router returns no tools "
        f"and query is short; was called {len(plan_query_calls)}×"
    )
    assert len(extractor_calls) == 0, (
        "memory extractor should NOT be called when planner is skipped "
        "(reply-only plan means no memory enrichment)"
    )


def test_planner_runs_when_router_returns_real_tools(
    mock_config, db, dialogue_memory
):
    """Router returns real tools → planner still runs even for short query."""
    from jarvis.reply import engine as engine_mod
    from jarvis.tools.types import ToolExecutionResult

    mock_config.ollama_chat_model = "gpt-oss:20b"
    mock_config.llm_chat_model = "gpt-oss:20b"

    plan_query_calls = []

    def fake_plan_query(*args, **kwargs):
        plan_query_calls.append(1)
        return ["getWeather location='London'", "Reply to the user."]

    def fake_chat(*args, **kwargs):
        return {"message": {"role": "assistant", "content": "It's sunny!"}}

    with patch.object(engine_mod, "chat_with_messages", side_effect=fake_chat), \
         patch.object(engine_mod, "select_tools",
                       return_value=["getWeather", "stop"]), \
         patch.object(
             engine_mod,
             "extract_search_params_for_memory",
             return_value={"keywords": []},
         ), \
         patch.object(engine_mod, "plan_query", side_effect=fake_plan_query):
        engine_mod.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="what's the weather",
            dialogue_memory=dialogue_memory,
        )

    assert len(plan_query_calls) == 1, (
        f"plan_query MUST be called when router returns real tools; "
        f"was called {len(plan_query_calls)}×"
    )


def test_planner_runs_when_query_is_long_even_without_tools(
    mock_config, db, dialogue_memory
):
    """Router returns only ['stop'] but query is >8 words → planner runs."""
    from jarvis.reply import engine as engine_mod
    from jarvis.tools.types import ToolExecutionResult

    mock_config.ollama_chat_model = "gpt-oss:20b"
    mock_config.llm_chat_model = "gpt-oss:20b"

    plan_query_calls = []

    def fake_plan_query(*args, **kwargs):
        plan_query_calls.append(1)
        return ["searchMemory topic='user dietary preferences'",
                "Reply to the user."]

    def fake_chat(*args, **kwargs):
        return {"message": {"role": "assistant", "content": "You like pizza."}}

    with patch.object(engine_mod, "chat_with_messages", side_effect=fake_chat), \
         patch.object(engine_mod, "select_tools", return_value=["stop"]), \
         patch.object(
             engine_mod,
             "extract_search_params_for_memory",
             return_value={"keywords": []},
         ), \
         patch.object(engine_mod, "plan_query", side_effect=fake_plan_query):
        engine_mod.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="what do you know about my dietary preferences and restrictions",
            dialogue_memory=dialogue_memory,
        )

    assert len(plan_query_calls) == 1, (
        f"plan_query MUST be called for longer tool-free queries "
        f"that may need memory; was called {len(plan_query_calls)}×"
    )


def test_planner_not_skipped_on_router_fallback_to_all_tools(
    mock_config, db, dialogue_memory
):
    """Router falls back to all tools (timeout/no-match) → planner runs.
    The full-catalog fallback carries no signal, so skipping the planner
    would be wrong — only the router's positive 'none' decision qualifies."""
    from jarvis.reply import engine as engine_mod
    from jarvis.tools.types import ToolExecutionResult

    mock_config.ollama_chat_model = "gpt-oss:20b"
    mock_config.llm_chat_model = "gpt-oss:20b"

    plan_query_calls = []

    def fake_plan_query(*args, **kwargs):
        plan_query_calls.append(1)
        return ["Reply to the user."]

    def fake_chat(*args, **kwargs):
        return {"message": {"role": "assistant", "content": "Hi!"}}

    with patch.object(engine_mod, "chat_with_messages", side_effect=fake_chat), \
         patch.object(engine_mod, "select_tools",
                       return_value=["webSearch", "getWeather", "stop",
                                     "logMeal", "setTimer"]), \
         patch.object(
             engine_mod,
             "extract_search_params_for_memory",
             return_value={"keywords": []},
         ), \
         patch.object(engine_mod, "plan_query", side_effect=fake_plan_query):
        engine_mod.run_reply_engine(
            db=db,
            cfg=mock_config,
            tts=None,
            text="what's the weather",
            dialogue_memory=dialogue_memory,
        )

    assert len(plan_query_calls) == 1, (
        f"plan_query MUST be called when router falls back to all tools; "
        f"the 'all tools' fallback carries no signal and must not skip "
        f"the planner. Was called {len(plan_query_calls)}×"
    )


def test_recovery_record_keeps_current_successes_and_excludes_prior_requests(mock_config, db, dialogue_memory):
    from jarvis.reply import engine
    from jarvis.tools.types import ToolExecutionResult

    mock_config.llm_chat_model = mock_config.ollama_chat_model = "gemma4:e2b"
    dialogue_memory.add_message("user", "Check my meals.")
    dialogue_memory.record_tool_turn([{
        "role": "user", "content": "Meal history", "tool_name": "fetchMeals", "tool_failed": False,
    }])
    dialogue_memory.add_message("assistant", "Here is your meal history.")
    plan = ["localFiles operation='read' path='report.txt'",
            "localFiles operation='delete' path='report.txt'", "Reply to the user."]

    def chat(*args, **kwargs):
        system = kwargs['messages'][0]['content']
        assert 'Successful tool results for this request: ["localFiles"]' in system
        assert 'Successful tool results for this request: ["fetchMeals"' not in system
        return _assistant_content("I read the report but cannot delete it yet.")

    with patch.object(engine, 'plan_query', return_value=plan), \
         patch.object(engine, 'select_tools', return_value=['localFiles', 'stop']), \
         patch.object(engine, '_resolve_plan_step', side_effect=[
             ('localFiles', {'operation': 'read', 'path': 'report.txt'}), None,
         ]), \
         patch.object(engine, 'run_tool_with_retries', return_value=ToolExecutionResult(
             success=True, reply_text='The report contents are available.')), \
         patch.object(engine, 'chat_with_messages', side_effect=chat):
        reply = engine.run_reply_engine(db, mock_config, None, 'Read the report, then delete it.', dialogue_memory)
    assert reply == "I read the report but cannot delete it yet."


@pytest.mark.parametrize('claim', ['I deleted the meal.', 'Öğün silindi.', '{"reply":"Deleted."}'])
def test_unexecuted_action_retries_before_delivering_a_completion(monkeypatch, mock_config, db, dialogue_memory, claim):
    import json
    from datetime import datetime, timezone
    from jarvis.reply import engine

    mock_config.llm_chat_model = mock_config.ollama_chat_model = 'gemma4:e2b'
    mock_config.tool_result_digest_enabled = False
    record = db.insert_meal(datetime.now(timezone.utc).isoformat(), 'test', 'Meal fixture')
    dialogue_memory.add_message('user', 'I ate the meal fixture.')
    dialogue_memory.record_tool_turn([{
        'role':'user', 'tool_name':'logMeal', 'tool_failed':False, 'content':'Meal logged.',
        'resource_references':[{'kind':'meal','id':record,'label':'Meal fixture'}],
    }])
    dialogue_memory.add_message('assistant', 'The meal was recorded.')
    replies = iter([
        _assistant_content(claim),
        _assistant_content('tool_calls: ' + json.dumps([{'type':'function','function':{'name':'deleteMeal','arguments':{'id':record}}}])),
        _assistant_content('The recorded meal was deleted.'),
    ])
    monkeypatch.setattr(engine, 'select_tools', lambda **kwargs: ['deleteMeal', 'stop'])
    monkeypatch.setattr(engine, 'plan_query', lambda **kwargs: [f"deleteMeal id='{record}'", 'Reply to the user.'])
    monkeypatch.setattr(engine, '_resolve_plan_step', lambda **kwargs: None)
    def chat(**kwargs):
        if kwargs['messages'][-1].get('content', '').startswith('[Execution status]'):
            assert f'"id": {record}' in kwargs['messages'][-1]['content']
        return next(replies)
    monkeypatch.setattr(engine, 'chat_with_messages', chat)
    reply = engine.run_reply_engine(db, mock_config, None, 'Delete the recorded meal.', dialogue_memory)
    assert reply == 'The recorded meal was deleted.'
    assert db.get_meals_between('2000', '2100') == []


@pytest.mark.parametrize('envelope', [{"question":"Which record should I remove?"}, {"blocker":"The record cannot be identified."}])
def test_unexecuted_action_can_return_a_clarification_or_blocker(monkeypatch, mock_config, db, dialogue_memory, envelope):
    import json
    from jarvis.reply import engine
    mock_config.llm_chat_model = mock_config.ollama_chat_model = 'gemma4:e2b'
    monkeypatch.setattr(engine, 'select_tools', lambda **kwargs: ['deleteMeal', 'stop'])
    monkeypatch.setattr(engine, 'plan_query', lambda **kwargs: ['deleteMeal the specified meal', 'Reply to the user.'])
    monkeypatch.setattr(engine, '_resolve_plan_step', lambda **kwargs: None)
    monkeypatch.setattr(engine, 'chat_with_messages', lambda **kwargs: _assistant_content(json.dumps(envelope)))
    reply = engine.run_reply_engine(db, mock_config, None, 'Delete the recorded meal.', dialogue_memory)
    assert reply == next(iter(envelope.values()))


@pytest.mark.parametrize('response', [
    'I deleted the meal.', '{"question":[]}', '{"question":""}',
])
def test_unexecuted_action_does_not_deliver_repeated_completion_claims(monkeypatch, mock_config, db, dialogue_memory, response):
    from jarvis.reply import engine
    mock_config.llm_chat_model = mock_config.ollama_chat_model = 'gemma4:e2b'
    mock_config.agentic_max_turns = 3
    monkeypatch.setattr(engine, 'select_tools', lambda **kwargs: ['deleteMeal', 'stop'])
    monkeypatch.setattr(engine, 'plan_query', lambda **kwargs: ['deleteMeal the specified meal', 'Reply to the user.'])
    monkeypatch.setattr(engine, '_resolve_plan_step', lambda **kwargs: None)
    monkeypatch.setattr(engine, 'chat_with_messages', lambda **kwargs: _assistant_content(response))
    reply = engine.run_reply_engine(db, mock_config, None, 'Delete the recorded meal.', dialogue_memory)
    assert reply == "Ich konnte die angeforderte Aktion nicht ausführen. Bitte versuche es erneut oder liefere die fehlenden Details."


def test_clarification_is_delivered_when_action_cannot_run(monkeypatch, mock_config, db, dialogue_memory):
    from jarvis.reply import engine
    mock_config.llm_chat_model = mock_config.ollama_chat_model = 'gemma4:e2b'
    mock_config.agentic_max_turns = 3
    monkeypatch.setattr(engine, 'select_tools', lambda **kwargs: ['deleteMeal', 'stop'])
    monkeypatch.setattr(engine, 'plan_query', lambda **kwargs: ['deleteMeal the specified meal', 'Reply to the user.'])
    monkeypatch.setattr(engine, '_resolve_plan_step', lambda **kwargs: None)
    monkeypatch.setattr(engine, 'chat_with_messages', lambda **kwargs: _assistant_content('{"question":"Which record?"}'))
    reply = engine.run_reply_engine(db, mock_config, None, 'Delete the recorded meal.', dialogue_memory)
    assert reply == "Which record?"


@pytest.mark.parametrize('discovery_tool', ['toolSearchTool', 'searchSkills', 'readSkill'])
def test_discovery_without_execution_cannot_confirm_a_planned_action(monkeypatch, mock_config, db, dialogue_memory, discovery_tool):
    from jarvis.reply import engine
    from jarvis.tools.types import ToolExecutionResult
    import json

    mock_config.skills_enabled = discovery_tool != 'toolSearchTool'
    mock_config.llm_chat_model = mock_config.ollama_chat_model = 'gemma4:e2b'
    mock_config.agentic_max_turns = 4
    monkeypatch.setattr(engine, 'select_tools', lambda **kwargs: ['deleteMeal', 'stop'])
    monkeypatch.setattr(engine, 'plan_query', lambda **kwargs: ['deleteMeal the specified meal', 'Reply to the user.'])
    monkeypatch.setattr(engine, '_resolve_plan_step', lambda **kwargs: None)
    replies = iter([
        _assistant_content('tool_calls: ' + json.dumps([{'function': {
            'name': discovery_tool, 'arguments': {'path': 'test/SKILL.md'} if discovery_tool == 'readSkill' else {'query': 'delete meal'}}}])),
        _assistant_content('I deleted the meal.'),
        _assistant_content('I deleted the meal.'),
    ])
    monkeypatch.setattr(engine, 'chat_with_messages', lambda **kwargs: next(replies))
    monkeypatch.setattr(engine, 'run_tool_with_retries', lambda *args, **kwargs: ToolExecutionResult(
        success=True, reply_text=json.dumps({'already_loaded': True}) if discovery_tool == 'readSkill' else 'The deletion tool is available.'))
    reply = engine.run_reply_engine(db, mock_config, None, 'Delete the recorded meal.', dialogue_memory)
    assert reply == "Ich konnte die angeforderte Aktion nicht ausführen. Bitte versuche es erneut oder liefere die fehlenden Details."


def test_exhausted_recovery_without_execution_cannot_deliver_digest_completion(monkeypatch, mock_config, db, dialogue_memory):
    from jarvis.reply import engine
    from jarvis.tools.types import ToolExecutionResult

    mock_config.llm_chat_model = mock_config.ollama_chat_model = 'gemma4:e2b'
    mock_config.agentic_max_turns = 1
    monkeypatch.setattr(engine, 'select_tools', lambda **kwargs: ['deleteMeal', 'stop'])
    monkeypatch.setattr(engine, 'plan_query', lambda **kwargs: ['deleteMeal the specified meal', 'Reply to the user.'])
    monkeypatch.setattr(engine, '_resolve_plan_step', lambda **kwargs: None)
    monkeypatch.setattr(engine, 'chat_with_messages', lambda **kwargs: _assistant_content(
        'tool_calls: [{"function":{"name":"toolSearchTool","arguments":{"query":"delete meal"}}}]'))
    monkeypatch.setattr(engine, 'run_tool_with_retries', lambda *args, **kwargs: ToolExecutionResult(
        success=True, reply_text='The deletion tool is available.'))
    monkeypatch.setattr(engine, 'digest_loop_for_max_turns', lambda **kwargs: 'I deleted the meal.')
    reply = engine.run_reply_engine(db, mock_config, None, 'Delete the recorded meal.', dialogue_memory)
    assert reply == "Ich konnte die angeforderte Aktion nicht ausführen. Bitte versuche es erneut oder liefere die fehlenden Details."


@pytest.mark.parametrize('requested', [1, 2])
def test_planned_actions_are_reported_as_completed_calls_without_losing_repeated_requests(
        monkeypatch, mock_config, db, dialogue_memory, requested):
    import json
    from jarvis.reply import engine
    from jarvis.tools.types import ToolExecutionResult
    mock_config.llm_chat_model = mock_config.ollama_chat_model = 'gemma4:e2b'
    mock_config.planner_enabled = True
    actions = []
    monkeypatch.setattr(engine, 'select_tools', lambda *a, **k: ['timer', 'stop'])
    monkeypatch.setattr(engine, 'extract_search_params_for_memory', lambda *a, **k: {'keywords': []})
    monkeypatch.setattr(engine, 'plan_query', lambda *a, **k: ['timer set tea'] * requested + ['Reply to the user.'])
    args = {'action': 'set', 'minutes': 5, 'label': 'tea', 'expiry_announcement': 'Tea is ready'}
    monkeypatch.setattr(engine, '_resolve_plan_step', lambda **kw: ('timer', dict(args)))
    def execute(**kw):
        actions.append(dict(kw['tool_args']))
        return ToolExecutionResult(success=True, reply_text='Countdown state: running\nElapsed: false')
    monkeypatch.setattr(engine, 'run_tool_with_retries', execute)
    def backend(*a, **kw):
        messages = kw.get('messages') or a[2]
        assert not any(m.get('tool_calls') for m in messages), 'Planner-owned text requests retain the text protocol'
        calls = {c['id'] for m in messages
                 for c in (json.loads(m['content']).get('tool_calls', [])
                           if m.get('role') == 'assistant' and (m.get('content') or '').startswith('{')
                           else m.get('tool_calls', []))
                 if c.get('function', {}).get('name') == 'timer'}
        completed = {m.get('tool_call_id') for m in messages if m.get('tool_name') == 'timer'}
        if len(calls & completed) >= requested:
            return _assistant_content('The requested timers are running.')
        return _assistant_content('tool_calls: '+json.dumps([{'id': 'retry', 'type': 'function',
            'function': {'name': 'timer', 'arguments': {**args, 'expiry_announcement': 'Your tea is ready'}}}]))
    monkeypatch.setattr(engine, 'chat_with_messages', backend)
    result = engine.run_reply_engine(db, mock_config, None, 'Start the requested tea timers.', dialogue_memory)
    assert result == 'The requested timers are running.'
    assert len(actions) == requested
    recorded = dialogue_memory.get_recent_turns_with_tools()
    saved_calls = [call for message in recorded for call in message.get('tool_calls', [])
                   if call.get('function', {}).get('name') == 'timer']
    assert len(saved_calls) == requested
    assert all(call['function']['arguments'] == args for call in saved_calls)
    saved_results = {message.get('tool_call_id') for message in recorded if message.get('tool_name') == 'timer'}
    assert {call['id'] for call in saved_calls} == saved_results
