"""Phase 22: deterministic routing, bounded tool selection and context safety.

These tests use mocks to prove that recognized fast paths never reach memory,
tool selection, planner, web search or the LLM, and that oversized requests
are handled without an identical retry.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from jarvis.config import get_default_config
from jarvis.listening.intent_router import arithmetic_reply, is_incomplete_input
from jarvis.reply import engine
from jarvis.llm import ContextOverflowError
from jarvis.tools.types import ToolExecutionResult


def _cfg():
    return SimpleNamespace(**get_default_config())


def _forbidden(label):
    def _fail(*args, **kwargs):
        raise AssertionError(f"forbidden subsystem called: {label}")
    return _fail


def _run(text, *, allow_chat=False, tool_reply="Disk: 10,0% frei."):
    calls = []

    def forbidden(label):
        def _fail(*args, **kwargs):
            calls.append(label)
            raise AssertionError(f"forbidden subsystem called: {label}")
        return _fail

    def tool(**kwargs):
        calls.append(("tool", kwargs.get("tool_name"), kwargs.get("tool_args")))
        return ToolExecutionResult(success=True, reply_text=tool_reply)

    def chat(**kwargs):
        calls.append(("chat", kwargs.get("tools"), kwargs.get("extra_options")))
        return {"message": {"content": "Antwort."}}

    patches = [
        patch.object(engine, "select_tools", side_effect=forbidden("select_tools")),
        patch.object(engine, "plan_query", side_effect=forbidden("plan_query")),
        patch.object(engine, "extract_search_params_for_memory",
                     side_effect=forbidden("memory_extraction")),
    ]
    if allow_chat:
        patches.append(patch.object(engine, "chat_with_messages", side_effect=chat))
    else:
        patches.append(patch.object(engine, "chat_with_messages",
                                   side_effect=forbidden("chat")))
    tool_side_effect = (
        forbidden("tool")
        if text in {
            "wie gehts dir", "wie geht's", "wie geht es dir", "was machst du",
            "wie läuft's", "schön dich zu hören", "hallo", "wie heißt du",
            "xyzzy",
        }
        else tool
    )
    # The deterministic path imports the runner from the registry at call
    # time; the main loop uses the engine-global. Patch both so the fake is
    # authoritative regardless of the path.
    patches.append(patch.object(engine, "run_tool_with_retries",
                               side_effect=tool_side_effect))
    patches.append(patch("jarvis.tools.registry.run_tool_with_retries",
                        side_effect=tool_side_effect))

    for context in patches:
        context.start()
    try:
        reply = engine.run_reply_engine(
            db=None, cfg=_cfg(), tts=None, text=text,
            dialogue_memory=None, language="de",
        )
    finally:
        for context in reversed(patches):
            context.stop()
    return reply, calls


@pytest.mark.parametrize("text,expected", [
    ("wie gehts dir", "mir geht es gut"),
    ("wie geht's", "mir geht es gut"),
    ("wie geht es dir", "mir geht es gut"),
    ("was machst du", "bereit zu helfen"),
    ("wie läuft's", "mir geht es gut"),
    ("schön dich zu hören", "Schön, dich zu hören"),
    ("Hallo", "Hallo"),
])
def test_smalltalk_bypasses_memory_tools_planner_and_llm(text, expected):
    reply, calls = _run(text)
    assert expected in reply
    assert calls == []


def test_identity_is_deterministic_and_cheap():
    reply, calls = _run("Wie heißt du?")
    assert reply == "Ich bin Jarvis."
    assert calls == []


@pytest.mark.parametrize("text,expected", [
    ("Was ist 1234*56?", "1234*56 ist 69104."),
    ("1234*56", "1234*56 ist 69104."),
    ("Was ist 2 + 2?", "2 + 2 ist 4."),
    ("Was ist 10 / 4?", "10 / 4 ist 2.5."),
])
def test_arithmetic_reply_is_deterministic(text, expected):
    assert arithmetic_reply(text) == expected


@pytest.mark.parametrize("text", [
    "Was ist die Hauptstadt von Deutschland?",
    "Wie viel RAM habe ich?",
    "Was ist 1/0?",
    "Was isst du gern?",
])
def test_arithmetic_helper_rejects_non_expressions(text):
    assert arithmetic_reply(text) is None


@pytest.mark.parametrize("text", [
    "Wie viel", "wie viel", "Wie viele", "Wie viel RAM", "Was ist",
])
def test_quantity_fragments_are_incomplete(text):
    assert is_incomplete_input(text)


def test_arithmetic_bypasses_planner_tools_and_llm():
    reply, calls = _run("Was ist 1234*56?")
    assert "69104" in reply
    assert calls == []


def test_quantity_fragment_bypasses_planner_tools_and_llm():
    reply, calls = _run("Wie viel")
    assert "präzisieren" in reply.lower()
    assert calls == []


@pytest.mark.parametrize("text", [
    "viel speicher ist noch zu verfügung",
    "wie viel speicherplatz ist noch frei",
    "wie viel speicher ist noch verfügbar",
    "wie viel platz habe ich noch",
    "wie voll ist meine festplatte",
    "wie viel speicher habe ich noch zur verfügung",
    "wie viel speicher ist noch da",
])
def test_disk_intent_uses_system_tool_directly(text):
    reply, calls = _run(text, tool_reply="Platten auf /: 42,0% frei.")
    assert calls == [("tool", "getSystemStats", {"metric": "disk"})]
    assert "Platten" in reply


@pytest.mark.parametrize("text,metric", [
    ("wie viel RAM ist belegt", "ram"),
    ("wie viel Arbeitsspeicher ist frei", "ram"),
    ("wie hoch ist meine CPU-Auslastung", "cpu"),
    ("wie ist der Systemstatus", "all"),
    ("wie viel RAM und Speicherplatz ist frei", "all"),
])
def test_system_intents_use_the_right_metric(text, metric):
    reply, calls = _run(text, tool_reply="Systemwerte")
    assert calls == [("tool", "getSystemStats", {"metric": metric})]


def test_knowledge_question_uses_chat_without_tools_or_planner():
    reply, calls = _run(
        "Was ist die Hauptstadt von Frankreich?",
        allow_chat=True,
    )
    assert reply == "Antwort."
    assert len(calls) == 1
    assert calls[0][0] == "chat"
    assert calls[0][1] is None
    assert calls[0][2] is None


def test_unrecognized_input_gets_clarification_without_web_search():
    reply, calls = _run("xyzzy")
    assert "präzisieren" in reply or "clarify" in reply
    assert calls == []


def test_context_budget_trims_history_but_keeps_current_request():
    from jarvis.reply.engine import (
        _CONTEXT_BUDGET, _ensure_context_budget, _estimate_message_tokens,
    )

    messages = [
        {"role": "system", "content": "system " * 2000},
        {"role": "user", "content": "old " * 2000},
        {"role": "assistant", "content": "old reply " * 2000},
        {"role": "user", "content": "CURRENT REQUEST"},
    ]
    assert _estimate_message_tokens(messages) > _CONTEXT_BUDGET
    assert _ensure_context_budget(messages, 3) is True
    assert messages[-1]["content"] == "CURRENT REQUEST"
    assert any(m.get("content") == "system " * 2000 for m in messages)


def test_engine_handles_context_overflow_without_identical_retry():
    calls = []

    def overflow(**kwargs):
        calls.append(kwargs)
        raise ContextOverflowError("context length exceeded")

    with patch.object(engine, "chat_with_messages", side_effect=overflow):
        reply = engine.run_reply_engine(
            db=None,
            cfg=_cfg(),
            tts=None,
            text="Was ist die Hauptstadt von Frankreich?",
            dialogue_memory=None,
            language="de",
        )
    assert reply == (
        "Die Anfrage ist zu lang für den verfügbaren Kontext. "
        "Bitte kürze sie oder teile sie in Teilen."
    )
    assert len(calls) == 1


def test_routing_diagnostic_does_not_log_user_text(capsys, monkeypatch):
    monkeypatch.setenv("JARVIS_VOICE_DEBUG", "1")
    reply, calls = _run("wie gehts dir")
    assert calls == []
    assert "mir geht es gut" in reply
    err = capsys.readouterr().err
    assert "intent=smalltalk" in err
    assert "memory=no" in err and "planner=no" in err
    assert "tools=no" in err and "llm=no" in err
    assert "wie gehts dir" not in err
