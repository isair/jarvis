"""Phase 68.2: opt-in LLM intent resolver and engine integration.

The resolver must never execute a tool or invent parameters. The engine
integration is isolated behind ``intent_resolver_enabled`` (default false), so
the deterministic path must be unchanged when the flag is off.
"""

import pytest
from unittest.mock import MagicMock, patch

from jarvis.reply import engine
from jarvis.reply.intent import Intent
from jarvis.reply.intent_resolver import resolve_intent

pytestmark = pytest.mark.unit


VOLUME_SCHEMA = {
    "type": "object",
    "description": "Set, raise, lower or query volume",
    "inputSchema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["get", "set", "up", "down"]},
            "percent": {"type": "integer", "minimum": 0, "maximum": 100},
        },
        "required": ["action"],
    },
}


WEB_SEARCH_SCHEMA = {
    "type": "object",
    "properties": {"search_query": {"type": "string"}},
    "required": ["search_query"],
}


def _schemas():
    return {
        "setVolume": {"description": "Volume", "inputSchema": VOLUME_SCHEMA["inputSchema"]},
        "webSearch": {"description": "Web search", "inputSchema": WEB_SEARCH_SCHEMA},
    }


class FakeBackend:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def direct(self, model, system, user, **kwargs):
        self.calls.append((model, system, user, kwargs))
        return self.payload


def _recent():
    return [
        {"role": "user", "content": "Wie viel RAM habe ich?"},
        {"role": "tool", "tool_name": "getSystemStats",
         "content": "RAM: 51.9% belegt.", "structured": {"metric": "ram", "used_percent": 51.9}},
    ]


def test_resolver_returns_validated_intent():
    backend = FakeBackend(
        '{"intent":"tool","tool":"setVolume","args":{"action":"up"},'
        '"confidence":0.9,"needs_clarification":false,"references":[],"reasoning":"louder"}'
    )
    intent = resolve_intent(
        cfg=None, query="Mach es lauter", recent_messages=_recent(),
        tool_schemas=_schemas(), llm_backend=backend, llm_model="test-model",
    )
    assert intent is not None
    assert intent.tool == "setVolume"
    assert intent.args == {"action": "up"}
    assert backend.calls and backend.calls[0][0] == "test-model"


def test_resolver_rejects_unknown_tool():
    backend = FakeBackend('{"intent":"tool","tool":"nope","args":{},"confidence":0.9}')
    assert resolve_intent(
        cfg=None, query="Mach lauter", recent_messages=_recent(),
        tool_schemas=_schemas(), llm_backend=backend, llm_model="m",
    ) is None


def test_resolver_rejects_placeholder_in_args():
    backend = FakeBackend(
        '{"intent":"tool","tool":"setVolume","args":{"action":"set","percent":"<p>"},"confidence":0.9}'
    )
    assert resolve_intent(
        cfg=None, query="Setze auf <p>", recent_messages=_recent(),
        tool_schemas=_schemas(), llm_backend=backend, llm_model="m",
    ) is None


def test_resolver_missing_required_arg_becomes_clarification():
    backend = FakeBackend(
        '{"intent":"tool","tool":"setVolume","args":{},"confidence":0.9,'
        '"needs_clarification":true,"clarification_question":"Auf welchen Wert?"}'
    )
    intent = resolve_intent(
        cfg=None, query="Setze die Lautstärke", recent_messages=_recent(),
        tool_schemas=_schemas(), llm_backend=backend, llm_model="m",
    )
    assert intent is not None
    assert intent.kind == "clarify"
    assert intent.clarification_question == "Auf welchen Wert?"


def test_resolver_low_confidence_tool_returns_none():
    backend = FakeBackend(
        '{"intent":"tool","tool":"setVolume","args":{"action":"up"},"confidence":0.1}'
    )
    assert resolve_intent(
        cfg=None, query="Mach es lauter", recent_messages=_recent(),
        tool_schemas=_schemas(), llm_backend=backend, llm_model="m",
        confidence_threshold=0.55,
    ) is None


def test_resolver_llm_exception_returns_none():
    class Boom:
        def direct(self, *args, **kwargs):
            raise RuntimeError("down")

    assert resolve_intent(
        cfg=None, query="Mach lauter", recent_messages=_recent(),
        tool_schemas=_schemas(), llm_backend=Boom(), llm_model="m",
    ) is None


def test_resolver_empty_payload_returns_none():
    assert resolve_intent(
        cfg=None, query="Mach lauter", recent_messages=_recent(),
        tool_schemas=_schemas(), llm_backend=FakeBackend("not json"), llm_model="m",
    ) is None


def test_resolver_uses_fast_model_and_timeout():
    backend = FakeBackend('{"intent":"chat","confidence":0.9}')
    resolve_intent(
        cfg=None, query="Hallo", recent_messages=_recent(),
        tool_schemas=_schemas(), llm_backend=backend, llm_model="fast-model",
        timeout_sec=2.5,
    )
    kwargs = backend.calls[0][3]
    assert kwargs["timeout_sec"] == 2.5
    assert kwargs["max_tokens"] == 256

# ---------------------------------------------------------------------------
# Engine decision logic (flag, candidate rules, actions)
# ---------------------------------------------------------------------------


def _cfg(enabled: bool):
    from types import SimpleNamespace

    return SimpleNamespace(
        intent_resolver_enabled=enabled,
        intent_resolver_timeout_sec=2.0,
        intent_confidence_threshold=0.55,
        llm_chat_model="m",
    )


WEB_SEARCH_SCHEMA = {
    "type": "object",
    "properties": {"search_query": {"type": "string"}},
    "required": ["search_query"],
}


def _schemas():
    return {
        "setVolume": {"description": "Volume", "inputSchema": VOLUME_SCHEMA["inputSchema"]},
        "webSearch": {"description": "Web search", "inputSchema": WEB_SEARCH_SCHEMA},
    }


def test_decision_disabled_by_default(monkeypatch):
    monkeypatch.setattr(
        engine, "_maybe_resolve_intent",
        lambda *a, **k: pytest.fail("resolver must not run when disabled"),
    )
    intent, action = engine._intent_resolver_decision(
        _cfg(False), "Mach es lauter", [], _schemas(),
        router_said_no_tools=True, reply_only=False, greeting=False, knowledge=False,
    )
    assert intent is None and action == "none"


def test_decision_skips_on_deterministic_hit(monkeypatch):
    monkeypatch.setattr(
        engine, "_maybe_resolve_intent",
        lambda *a, **k: pytest.fail("resolver must not run with a deterministic hit"),
    )
    intent, action = engine._intent_resolver_decision(
        _cfg(True), "Mach es lauter", [], _schemas(),
        router_said_no_tools=False, reply_only=False, greeting=False, knowledge=False,
    )
    assert intent is None and action == "none"


def test_decision_skips_for_reply_only_and_greetings(monkeypatch):
    monkeypatch.setattr(
        engine, "_maybe_resolve_intent",
        lambda *a, **k: pytest.fail("resolver must not run for chat/greetings"),
    )
    for kwargs in (
        {"router_said_no_tools": True, "reply_only": True, "greeting": False, "knowledge": False},
        {"router_said_no_tools": True, "reply_only": False, "greeting": True, "knowledge": False},
        {"router_said_no_tools": True, "reply_only": False, "greeting": False, "knowledge": True},
    ):
        intent, action = engine._intent_resolver_decision(
            _cfg(True), "Mach es lauter", [], _schemas(), **kwargs
        )
        assert intent is None and action == "none"


def test_decision_skips_long_explicit_query_without_reference(monkeypatch):
    monkeypatch.setattr(
        engine, "_maybe_resolve_intent",
        lambda *a, **k: pytest.fail("resolver must not run for long explicit queries"),
    )
    long_query = (
        "Bitte beschreibe mir ausführlich die Unterschiede zwischen RAM und "
        "virtueller Speicherung beim Rechner"
    )
    intent, action = engine._intent_resolver_decision(
        _cfg(True), long_query, [], _schemas(),
        router_said_no_tools=True, reply_only=False, greeting=False, knowledge=False,
    )
    assert intent is None and action == "none"


def test_decision_short_ambiguous_resolves_tool(monkeypatch):
    monkeypatch.setattr(
        engine, "_maybe_resolve_intent",
        lambda *a, **k: Intent(
            kind="tool", tool="setVolume", args={"action": "up"}, confidence=0.9
        ),
    )
    intent, action = engine._intent_resolver_decision(
        _cfg(True), "Mach es lauter", [], _schemas(),
        router_said_no_tools=True, reply_only=False, greeting=False, knowledge=False,
    )
    assert action == "tool"
    assert intent is not None and intent.tool == "setVolume"


def test_decision_short_ambiguous_resolves_chat(monkeypatch):
    monkeypatch.setattr(
        engine, "_maybe_resolve_intent",
        lambda *a, **k: Intent(kind="chat", confidence=0.9),
    )
    intent, action = engine._intent_resolver_decision(
        _cfg(True), "Das ist interessant", [], _schemas(),
        router_said_no_tools=True, reply_only=False, greeting=False, knowledge=False,
    )
    assert action == "chat"
    assert intent is not None and intent.kind == "chat"


def test_decision_clarification(monkeypatch):
    monkeypatch.setattr(
        engine, "_maybe_resolve_intent",
        lambda *a, **k: Intent(
            kind="clarify",
            confidence=0.9,
            needs_clarification=True,
            clarification_question="Auf welchen Wert?",
        ),
    )
    intent, action = engine._intent_resolver_decision(
        _cfg(True), "Setze die Lautstärke", [], _schemas(),
        router_said_no_tools=True, reply_only=False, greeting=False, knowledge=False,
    )
    assert action == "clarify"
    assert intent is not None and "Wert" in (intent.clarification_question or "")


def test_decision_reference_cue_long_query(monkeypatch):
    monkeypatch.setattr(
        engine, "_maybe_resolve_intent",
        lambda *a, **k: Intent(kind="tool", tool="getSystemStats",
                              args={"metric": "ram"}, confidence=0.85),
    )
    long_ref = "Und wie viel davon ist bei dem Laptop im Büro frei?"
    intent, action = engine._intent_resolver_decision(
        _cfg(True), long_ref, [], _schemas(),
        router_said_no_tools=True, reply_only=False, greeting=False, knowledge=False,
    )
    assert action == "tool"
    assert intent is not None and intent.tool == "getSystemStats"

def test_resolver_rejects_web_search_without_explicit_need():
    backend = FakeBackend(
        '{"intent":"tool","tool":"webSearch","args":{"search_query":"pause"},"confidence":0.9}'
    )
    intent = resolve_intent(
        cfg=None, query="Ich brauche eine Pause.", recent_messages=_recent(),
        tool_schemas=_schemas(), llm_backend=backend, llm_model="m",
    )
    assert intent is not None
    assert intent.kind == "chat"
    assert intent.tool is None


def test_resolver_accepts_web_search_with_explicit_need():
    backend = FakeBackend(
        '{"intent":"tool","tool":"webSearch","args":{"search_query":"LFM2.5 specs"},"confidence":0.9}'
    )
    intent = resolve_intent(
        cfg=None, query="Such mir mehr Informationen dazu.", recent_messages=_recent(),
        tool_schemas=_schemas(), llm_backend=backend, llm_model="m",
    )
    assert intent is not None and intent.tool == "webSearch"


def test_decision_tool_beats_chat_kind(monkeypatch):
    monkeypatch.setattr(
        engine, "_maybe_resolve_intent",
        lambda *a, **k: Intent(
            kind="chat", tool="setVolume", args={"action": "up"}, confidence=0.9
        ),
    )
    intent, action = engine._intent_resolver_decision(
        _cfg(True), "Mach es lauter", [], _schemas(),
        router_said_no_tools=True, reply_only=False, greeting=False, knowledge=False,
    )
    assert action == "tool"
    assert intent is not None and intent.tool == "setVolume"


def test_resolver_router_allowed_uncertain_multi_tool_short():
    cfg = _cfg(True)
    assert engine._resolver_router_allowed(
        ["webSearch", "stop"], "Und wie viel davon ist frei?", cfg,
        reply_only=False, greeting=False, knowledge=False,
    ) is True
    assert engine._resolver_router_allowed(
        ["setVolume", "stop"], "Mach es lauter", cfg,
        reply_only=False, greeting=False, knowledge=False,
    ) is False  # single non-generic tool is a confident hit


def test_resolver_router_not_allowed_long_explicit_multi_tool():
    cfg = _cfg(True)
    long_query = (
        "Bitte beschreibe mir ausführlich die Unterschiede zwischen RAM und "
        "virtueller Speicherung beim Rechner"
    )
    assert engine._resolver_router_allowed(
        ["webSearch", "getSystemStats"], long_query, cfg,
        reply_only=False, greeting=False, knowledge=False,
    ) is False


def test_resolver_web_search_chat_tool_is_downgraded():
    backend = FakeBackend(
        '{"intent":"chat","tool":"webSearch","args":{"search_query":"pause"},"confidence":0.9}'
    )
    intent = resolve_intent(
        cfg=None, query="Ich brauche eine Pause.", recent_messages=_recent(),
        tool_schemas=_schemas(), llm_backend=backend, llm_model="m",
    )
    assert intent is not None
    assert intent.kind == "chat"
    assert intent.tool is None


def test_format_tool_step_strings_and_numbers():
    from jarvis.reply.engine import _format_tool_step

    assert _format_tool_step("setVolume", {"action": "up"}) == "setVolume action='up'"
    assert _format_tool_step("getSystemStats", {"metric": "ram"}) == "getSystemStats metric='ram'"
    assert _format_tool_step("getSystemInfo", {}) == "getSystemInfo"


def test_context_fallback_uses_prior_tool_and_metric():
    schemas = {
        "getSystemStats": {
            "description": "System stats",
            "inputSchema": {
                "type": "object",
                "properties": {"metric": {"type": "string", "enum": ["ram", "cpu", "disk"]}},
                "required": [],
            },
        }
    }
    recent = [
        {"role": "tool", "tool_name": "getSystemStats",
         "content": "RAM: 50.2% belegt (7.7 von 15.6 GB frei)."},
    ]
    intent = engine._context_tool_for_followup(
        "Und wie viel davon ist frei?", recent, schemas
    )
    assert intent is not None
    assert intent.tool == "getSystemStats"
    assert intent.args == {"metric": "ram"}


def test_context_fallback_uses_last_user_metric_report():
    schemas = {
        "getSystemStats": {
            "description": "System stats",
            "inputSchema": {
                "type": "object",
                "properties": {"metric": {"type": "string", "enum": ["ram", "cpu", "disk"]}},
                "required": [],
            },
        }
    }
    recent = [
        {"role": "user", "content": "Wie viel RAM habe ich?"},
        {"role": "assistant", "content": "RAM: 50.2% belegt (7.7 von 15.6 GB frei)."},
    ]
    intent = engine._context_tool_for_followup(
        "Und wie viel davon ist frei?", recent, schemas
    )
    assert intent is not None
    assert intent.tool == "getSystemStats"
    assert intent.args == {"metric": "ram"}


def test_context_fallback_does_not_use_stale_metric_after_topic_change():
    schemas = {
        "getSystemStats": {
            "description": "System stats",
            "inputSchema": {"type": "object", "properties": {"metric": {"type": "string"}}, "required": []},
        }
    }
    recent = [
        {"role": "user", "content": "Wie viel RAM habe ich?"},
        {"role": "assistant", "content": "RAM: 50.2% belegt."},
        {"role": "user", "content": "Ich brauche eine Pause."},
    ]
    assert engine._context_tool_for_followup(
        "Und dann?", recent, schemas
    ) is None


def test_context_fallback_skips_tool_with_missing_required_args():
    schemas = {
        "webSearch": {
            "description": "Web search",
            "inputSchema": {
                "type": "object",
                "properties": {"search_query": {"type": "string"}},
                "required": ["search_query"],
            },
        }
    }
    recent = [
        {"role": "tool", "tool_name": "webSearch",
         "content": "Search results about RAM."},
    ]
    assert engine._context_tool_for_followup(
        "Und davon?", recent, schemas
    ) is None


def test_context_fallback_requires_followup_cue():
    schemas = {
        "getSystemStats": {
            "description": "System stats",
            "inputSchema": {"type": "object", "properties": {"metric": {"type": "string"}}, "required": []},
        }
    }
    recent = [
        {"role": "tool", "tool_name": "getSystemStats",
         "content": "RAM: 50.2% belegt."},
    ]
    assert engine._context_tool_for_followup(
        "Wie viel RAM habe ich?", recent, schemas
    ) is None


def test_router_generic_tools_count_as_no_tools():
    assert engine._router_reported_no_tools([]) is True
    assert engine._router_reported_no_tools(["stop"]) is True
    assert engine._router_reported_no_tools(["stop", "toolSearchTool"]) is True
    assert engine._router_reported_no_tools(["setVolume"]) is False
    assert engine._router_reported_no_tools(None) is False
