"""Phase 68.1: intent contract, validation, parser and coreference tests."""

import pytest

from jarvis.reply.coreference import resolve_references, summarize_structured_results
from jarvis.reply.intent import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    Intent,
    intent_from_payload,
    parse_intent_json,
    validate_intent,
)

pytestmark = pytest.mark.unit


VOLUMES_SCHEMA = {
    "type": "object",
    "description": "Set or query volume",
    "inputSchema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["get", "set", "up", "down"]},
            "percent": {"type": "integer", "minimum": 0, "maximum": 100},
        },
        "required": ["action"],
    },
}


def _schemas():
    return {"setVolume": VOLUMES_SCHEMA["inputSchema"]}


def test_parse_json_with_fences_and_prose():
    raw = 'Sure!\n```json\n{"intent":"tool","tool":"setVolume","args":{"action":"up"},"confidence":0.9}\n```'
    payload = parse_intent_json(raw)
    assert payload is not None
    assert payload["tool"] == "setVolume"


def test_parse_invalid_json_returns_none():
    assert parse_intent_json("not json") is None
    assert parse_intent_json("") is None


def test_intent_from_payload_defaults_and_clamps():
    intent = intent_from_payload({
        "intent": "tool",
        "tool": "setVolume",
        "args": {"action": "up"},
        "confidence": 5,
    })
    assert intent.kind == "tool"
    assert intent.tool == "setVolume"
    assert intent.confidence == 1.0


def test_validate_unknown_tool_rejected():
    intent = Intent(kind="tool", tool="doesNotExist", args={}, confidence=0.9)
    ok, error, _ = validate_intent(intent, _schemas())
    assert not ok
    assert error == "unknown_tool"


def test_validate_missing_required_arg_becomes_clarification():
    intent = Intent(kind="tool", tool="setVolume", args={}, confidence=0.9)
    ok, error, validated = validate_intent(intent, _schemas())
    assert ok is True  # clarification is valid
    assert error is None
    assert validated.kind == "clarify"
    assert validated.needs_clarification is True
    assert "action" in (validated.clarification_question or "")


def test_validate_placeholders_rejected():
    intent = Intent(
        kind="tool",
        tool="setVolume",
        args={"action": "set", "percent": "<percent>"},
        confidence=0.9,
    )
    ok, error, _ = validate_intent(intent, _schemas())
    assert not ok
    assert error == "placeholder_argument"


def test_validate_valid_tool_passes():
    intent = Intent(kind="tool", tool="setVolume", args={"action": "up"}, confidence=0.9)
    ok, error, _ = validate_intent(intent, _schemas())
    assert ok and error is None


def test_validate_chat_needs_no_tool():
    intent = Intent(kind="chat", confidence=0.8)
    ok, error, _ = validate_intent(intent, _schemas())
    assert ok and error is None


def test_validate_chat_with_unknown_tool_rejected():
    intent = Intent(kind="chat", tool="exact registered tool", args={}, confidence=0.9)
    ok, error, _ = validate_intent(intent, _schemas())
    assert not ok
    assert error == "unknown_tool"


def test_validate_clarification_without_question_rejected():
    intent = Intent(kind="clarify", confidence=0.9)
    ok, error, _ = validate_intent(intent, _schemas())
    assert not ok
    assert error == "missing_clarification_question"


def test_confidence_threshold_constant():
    assert 0.0 <= DEFAULT_CONFIDENCE_THRESHOLD <= 1.0


# ---------------------------------------------------------------------------
# Coreference
# ---------------------------------------------------------------------------


def test_summarize_structured_results_extracts_values():
    messages = [
        {"role": "user", "content": "Wie viel RAM habe ich?"},
        {
            "role": "tool",
            "tool_name": "getSystemStats",
            "content": "RAM: 51.9% belegt (7.5 von 15.6 GB frei).",
            "structured": {
                "metric": "ram",
                "used_percent": 51.9,
                "total_gb": 15.6,
                "free_gb": 7.5,
            },
        },
    ]
    summary = summarize_structured_results(messages)
    assert "ram" in summary
    assert "getSystemStats" in summary["ram"]
    assert "51.9" in summary["ram"]


def test_resolve_references_uses_recent_tool_result():
    messages = [
        {"role": "user", "content": "Wie viel RAM habe ich?"},
        {
            "role": "tool",
            "tool_name": "getSystemStats",
            "content": "RAM: 51.9% belegt.",
            "structured": {"metric": "ram", "used_percent": 51.9},
        },
        {"role": "user", "content": "Und wie viel davon ist frei?"},
    ]
    resolved = resolve_references("Und wie viel davon ist frei?", messages)
    assert "ram" in resolved or "frei" in resolved
    assert any("51.9" in value for value in resolved.values())


def test_resolve_references_returns_empty_for_unrelated_question():
    messages = [
        {"role": "user", "content": "Wie viel RAM habe ich?"},
        {
            "role": "tool",
            "tool_name": "getSystemStats",
            "content": "RAM: 51.9% belegt.",
            "structured": {"metric": "ram", "used_percent": 51.9},
        },
        {"role": "user", "content": "Was ist die Zeit?"},
    ]
    assert resolve_references("Was ist die Zeit?", messages) == {}


def test_resolve_references_handles_no_tool_results():
    assert resolve_references("Und dann?", []) == {}