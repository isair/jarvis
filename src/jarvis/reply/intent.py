"""Structured intents and validation for the General Intelligence Layer (Phase 68).

This module is deliberately free of I/O: it defines the intent contract and
pure validation helpers. The LLM-backed resolver lives in
``intent_resolver.py`` and is opt-in via ``intent_resolver_enabled``.

Design rules:
- Deterministic routing always wins; the resolver only runs when there is no
  confident deterministic hit.
- LLM output is never executed directly: unknown tools, missing required args,
  invented values and over-confident answers are rejected/clarified.
- The model may fill parameters from conversation context, but only for tools
  whose schema allows it and only when a validated source exists.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

# Confidence below this value falls back to the deterministic router/chat.
DEFAULT_CONFIDENCE_THRESHOLD = 0.55

# Tools that can change persistent state or affect the user beyond a reply.
# The resolver may propose them, but the engine must still apply the normal
# safety/confirmation path; these are flagged for the caller.
HIGH_RISK_TOOLS = frozenset({
    "setVolume", "setLight", "launchApp", "timer", "openApp",
})


@dataclass(frozen=True)
class Intent:
    """A validated, structured user intent.

    ``kind`` is one of: ``chat`` (answer directly), ``tool`` (call a tool),
    ``clarify`` (ask a question), ``multi`` (plan multiple steps).
    ``tool``/``args`` are only meaningful for tool/multi. ``references`` lists
    conversation entities that were used to resolve the intent (audit).
    """

    kind: str
    tool: Optional[str] = None
    args: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    references: tuple[str, ...] = ()
    reasoning: str = ""
    source: str = "resolver"  # "resolver" or "deterministic"

    def is_tool(self) -> bool:
        return self.kind in ("tool", "multi") and bool(self.tool)

    def is_chat(self) -> bool:
        return self.kind == "chat"


@dataclass
class IntentValidationError(Exception):
    message: str
    code: str


_REQUIRED_ARG_RE = re.compile(r"^(\w+)\s*$")
_PLACEHOLDER_RE = re.compile(r"^<[^<>]*>$")


def _schema_required(tool_schema: Optional[dict]) -> tuple[str, ...]:
    if not tool_schema:
        return ()
    required = tool_schema.get("required") or []
    if isinstance(required, list):
        return tuple(str(r) for r in required)
    return ()


def _schema_properties(tool_schema: Optional[dict]) -> dict:
    if not tool_schema:
        return {}
    props = tool_schema.get("properties") or {}
    return props if isinstance(props, dict) else {}


def _is_placeholder(value: Any) -> bool:
    return isinstance(value, str) and bool(_PLACEHOLDER_RE.match(value.strip()))


def validate_intent(
    intent: Intent,
    tool_schemas: dict[str, dict],
    *,
    allow_clarification: bool = True,
) -> tuple[bool, Optional[str], Intent]:
    """Validate an intent against the registered tool schemas.

    Returns ``(ok, error_code, intent)``. On failure ``intent`` is downgraded to
    a clarification (when allowed) or left for the deterministic fallback.
    Missing required args -> ``needs_clarification`` with a generic question;
    unknown tool -> rejection; placeholder args -> rejection (never invented).
    """
    if intent.kind not in ("chat", "tool", "clarify", "multi"):
        return False, "invalid_kind", intent
    if not isinstance(intent.confidence, (int, float)) or intent.confidence < 0:
        return False, "invalid_confidence", intent

    if intent.kind == "chat":
        # A chat intent may carry a tool hint; validate it so hallucinated
        # tool names never reach execution. Unknown tools are rejected and
        # missing required arguments become a clarification instead of a
        # silent no-op.
        if not intent.tool:
            return True, None, intent
        if intent.tool not in tool_schemas:
            return False, "unknown_tool", intent
        schema = tool_schemas.get(intent.tool) or {}
        props = _schema_properties(schema)
        required = _schema_required(schema)
        args = dict(intent.args or {})
        missing = [name for name in required if name not in args or args.get(name) in (None, "")]
        placeholders = [name for name, value in args.items() if _is_placeholder(value)]
        if placeholders:
            return False, "placeholder_argument", intent
        if missing:
            if not allow_clarification:
                return False, "missing_arguments", intent
            intent = Intent(
                kind="clarify",
                tool=None,
                args={},
                confidence=min(intent.confidence, DEFAULT_CONFIDENCE_THRESHOLD),
                needs_clarification=True,
                clarification_question=(
                    intent.clarification_question
                    or "Ich brauche noch eine Information: " + ", ".join(missing) + "."
                ),
                references=intent.references,
                reasoning=intent.reasoning,
                source=intent.source,
            )
            return True, None, intent
        return True, None, intent

    if intent.kind == "clarify":
        if not allow_clarification:
            return False, "clarification_not_allowed", intent
        if not intent.clarification_question:
            return False, "missing_clarification_question", intent
        return True, None, intent

    if intent.kind not in ("tool", "multi"):
        return False, "invalid_kind", intent
    if not intent.tool:
        return False, "missing_tool", intent
    if intent.tool not in tool_schemas:
        return False, "unknown_tool", intent

    schema = tool_schemas.get(intent.tool) or {}
    props = _schema_properties(schema)
    required = _schema_required(schema)
    args = dict(intent.args or {})

    # Never execute with unresolved placeholders or required values missing.
    missing = [name for name in required if name not in args or args.get(name) in (None, "")]
    placeholders = [name for name, value in args.items() if _is_placeholder(value)]
    if placeholders:
        # A placeholder in a non-required field is still unsafe for execution.
        return False, "placeholder_argument", intent
    if missing:
        if not allow_clarification:
            return False, "missing_arguments", intent
        question = intent.clarification_question or (
            "Ich brauche noch eine Information: " + ", ".join(missing) + "."
        )
        intent = Intent(
            kind="clarify",
            tool=None,
            args={},
            confidence=min(intent.confidence, DEFAULT_CONFIDENCE_THRESHOLD),
            needs_clarification=True,
            clarification_question=question,
            references=intent.references,
            reasoning=intent.reasoning,
            source=intent.source,
        )
        return True, None, intent

    # Unknown extra args are ignored by the tool but kept for diagnostics.
    return True, None, intent


def parse_intent_json(raw: str) -> Optional[dict]:
    """Extract a JSON object from model output (fences/prose tolerated)."""
    if not raw:
        return None
    text = raw.strip()
    # Strip common code fences.
    if text.startswith("```"):
        match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
        if match:
            text = match.group(1).strip()
    try:
        payload = json.loads(text)
    except (ValueError, TypeError):
        # Fall back to the first balanced {...} object.
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            payload = json.loads(text[start:end + 1])
        except (ValueError, TypeError):
            return None
    return payload if isinstance(payload, dict) else None


def intent_from_payload(payload: dict) -> Intent:
    """Build an Intent from a resolver payload, applying defaults safely."""
    kind = str(payload.get("intent") or payload.get("kind") or "chat").lower()
    tool = payload.get("tool")
    if isinstance(tool, dict):
        tool = tool.get("name")
    args = payload.get("args") or payload.get("parameters") or {}
    if not isinstance(args, dict):
        args = {}
    try:
        confidence = float(payload.get("confidence", 0.0))
    except (ValueError, TypeError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    refs = payload.get("references") or []
    if isinstance(refs, str):
        refs = [refs]
    if not isinstance(refs, list):
        refs = []
    return Intent(
        kind=kind,
        tool=str(tool) if tool else None,
        args=args,
        confidence=confidence,
        needs_clarification=bool(payload.get("needs_clarification", False)),
        clarification_question=(
            str(payload["clarification_question"])
            if payload.get("clarification_question") else None
        ),
        references=tuple(str(r) for r in refs),
        reasoning=str(payload.get("reasoning") or ""),
        source="resolver",
    )