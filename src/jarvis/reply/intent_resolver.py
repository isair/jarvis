"""LLM-backed structured intent resolution (Phase 68.2, opt-in).

The resolver asks the chat model for a small JSON decision and validates it
against the live tool catalog. It never executes a tool itself and never
trusts invented parameters: ``validate_intent`` rejects unknown tools,
placeholders and missing required arguments (which become a clarification).

The resolver is stateless and cheap: one call, bounded timeout, JSON-only
prompt. If anything fails, it returns ``None`` so the caller keeps the
deterministic router/chat path.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

from ..debug import debug_log
from ..llm import CHAT_CONTEXT_TOKENS
from ..tools.selection import _select_keyword
from .intent import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    Intent,
    intent_from_payload,
    parse_intent_json,
    validate_intent,
)

_RESOLVER_SYSTEM_PROMPT = (
    "You are Jarvis' intent classifier. Given a user utterance and recent "
    "dialogue, return ONE JSON object (no prose, no markdown) with these keys:\n"
    "{\n"
    '  "intent": "chat" | "tool" | "clarify" | "multi",\n'
    '  "tool": "exact registered tool name or null",\n'
    '  "args": {object matching that tool\'s input schema},\n'
    '  "confidence": 0.0-1.0,\n'
    '  "needs_clarification": true|false,\n'
    '  "clarification_question": "short German question or null",\n'
    '  "references": ["optional entities from prior turns used here"],\n'
    '  "reasoning": "one short sentence"\n'
    "}\n"
    "Rules:\n"
    "- Use a tool only when the request must read or change live state or an "
    "external system. Pure explanation/greeting/small talk -> \"chat\".\n"
    "- Pick the single best tool; for multi-step plans use \"multi\" and put the "
    "ordered steps in \"args\": {\"steps\": [\"tool args\", ...]}.\n"
    "- Do not invent values. If a required argument is missing and the user can "
    "supply it, set needs_clarification=true and ask one short question.\n"
    "- Resolve pronouns/implicit references using RECENT DIALOGUE when possible.\n"
    "- If uncertain about the tool, lower confidence and prefer clarification.\n"
    "- Return only the JSON object."
)


# Web search is only accepted for an explicit information request. Without
# this guard a 1.2B model can turn "Ich brauche eine Pause." into webSearch.
_WEB_NEED_RE = re.compile(
    r"\b(?:suche|such|suchn|finde|info|information|informationen|"
    r"aktuell|aktuellste|latest|news|recherche|recherchiere|web|internet|"
    r"google|im internet|online)\b",
    re.IGNORECASE,
)


def _web_search_needed(query: str) -> bool:
    return bool(_WEB_NEED_RE.search(query or ""))


def _format_catalog(tool_schemas: dict[str, dict]) -> str:
    lines = []
    for name, schema in tool_schemas.items():
        desc = schema.get("description") or ""
        lines.append(f"- {name}: {desc}")
    return "\n".join(lines) if lines else "(no tools)"


def _format_dialogue(recent_messages: list[dict], limit: int = 8) -> str:
    lines = []
    for msg in recent_messages[-limit:]:
        role = msg.get("role", "")
        content = str(msg.get("content", ""))[:500]
        lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "(empty)"


def resolve_intent(
    *,
    cfg,
    query: str,
    recent_messages: list[dict],
    tool_schemas: dict[str, dict],
    llm_backend,
    llm_model: str,
    timeout_sec: float = 8.0,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> Optional[Intent]:
    """Ask the model for a validated intent; return None on any failure.

    ``tool_schemas`` maps tool name -> JSON schema with a ``description`` and
    ``inputSchema``. The returned intent has already been schema-validated;
    on failure a clarification is returned when possible, otherwise None.
    """
    if not query or not query.strip():
        return None
    if not tool_schemas:
        return None

    started = time.monotonic()

    # Narrow the catalog to relevant tools first (keyword pre-filter) so the
    # prompt stays small and the model is not overwhelmed by 19 tools. Fall
    # back to the full catalog when the filter yields nothing.
    # Core tools are always offered so common requests (volume, light,
    # system stats, weather, time, web) can be resolved even when keyword
    # matching finds nothing. This keeps the catalog compact for a 1.2B model.
    _CORE_TOOLS = (
        "setVolume", "setLight", "getSystemStats", "getWeather", "getTime",
        "webSearch", "stop", "toolSearchTool",
    )
    try:
        narrowed_names = _select_keyword(query, tool_schemas, {})
    except Exception:  # noqa: BLE001
        narrowed_names = []
    if not narrowed_names:
        narrowed_names = [name for name in _CORE_TOOLS if name in tool_schemas]
    else:
        # Merge keyword hits with the core tools so common actions stay
        # available, but deduplicate.
        merged = list(dict.fromkeys(narrowed_names))
        for name in _CORE_TOOLS:
            if name in tool_schemas and name not in merged:
                merged.append(name)
        narrowed_names = merged
    # Cap to keep the prompt compact.
    if len(narrowed_names) > 10:
        narrowed_names = narrowed_names[:10]

    catalog = {
        name: {
            "description": (tool_schemas.get(name) or {}).get("description") or "",
            "inputSchema": (tool_schemas.get(name) or {}).get("inputSchema") or {},
        }
        for name in narrowed_names
        if name in tool_schemas
    }
    catalog_text = _format_catalog(catalog)
    dialogue = _format_dialogue(recent_messages)
    user_prompt = (
        "Decision rules (IMPORTANT):\n"
        "- If the user's intent clearly maps to a registered tool, you MUST set "
        "intent='tool' and tool to that exact name. Never return tool=null when "
        "a tool fits.\n"
        "- Only use intent='clarify' when a required argument is genuinely "
        "missing and the user can supply it.\n"
        "- Only use intent='chat' for pure conversation, explanation or greeting.\n"
        "- Always fill args per the tool schema; never return args={} for a tool.\n\n"
        "Examples (natural wording -> tool, always fill args):\n"
        '- "Mach es lauter." -> {"intent":"tool","tool":"setVolume","args":{"action":"up"},"confidence":0.9}\n'
        '- "Hier ist es zu dunkel." -> {"intent":"tool","tool":"setLight","args":{"action":"on"},"confidence":0.9}\n'
        '- "Ich verstehe kaum etwas." -> {"intent":"tool","tool":"setVolume","args":{"action":"up"},"confidence":0.9}\n'
        '- "Dreh den Ton etwas hoch." -> {"intent":"tool","tool":"setVolume","args":{"action":"up"},"confidence":0.9}\n'
        '- "Es ist mir zu laut." -> {"intent":"tool","tool":"setVolume","args":{"action":"down"},"confidence":0.9}\n'
        '- "Mach es etwas gemütlicher." -> {"intent":"tool","tool":"setLight","args":{"action":"on"},"confidence":0.9}\n'
        '- "Schalte das wieder aus." -> {"intent":"tool","tool":"setLight","args":{"action":"off"},"confidence":0.9}\n'
        '- "Wie viel RAM habe ich?" -> {"intent":"tool","tool":"getSystemStats","args":{"metric":"ram"},"confidence":0.9}\n'
        '- "Ist mein Rechner ausgelastet?" -> {"intent":"tool","tool":"getSystemStats","args":{"metric":"cpu"},"confidence":0.9}\n'
        '- "Was läuft im Hintergrund?" -> {"intent":"tool","tool":"getSystemStats","args":{"metric":"processes"},"confidence":0.9}\n'
        '- "Wie viel Speicher ist noch frei?" -> {"intent":"tool","tool":"getSystemStats","args":{"metric":"ram"},"confidence":0.9}\n'
        '- "Und wie viel davon ist frei?" -> {"intent":"tool","tool":"getSystemStats","args":{"metric":"ram"},"confidence":0.9}\n'
        '- "Was ist künstliche Intelligenz?" -> {"intent":"chat","tool":null,"args":{},"confidence":0.9}\n'
        '- "Erklär mir das einfacher." -> {"intent":"chat","tool":null,"args":{},"confidence":0.9}\n\n'
        "Argument rules:\n"
        "- getSystemStats metric must be one of: ram, cpu, disk, temperature, processes, all.\n"
        "- setVolume action must be one of: get, set, up, down. percent only for set.\n"
        "- setLight action must be one of: on, off, toggle.\n"
        "- If a required argument is missing, set needs_clarification=true and ask.\n\n"
        f"Registered tools (use EXACT names only):\n{catalog_text}\n\n"
        f"Recent dialogue:\n{dialogue}\n\n"
        f"User utterance: {query}\n\n"
        "Intent JSON:"
    )

    # Structured output constrains `tool` to the registered names when the
    # backend supports it (LM Studio does). Falls back to free JSON otherwise.
    tool_enum = list(catalog.keys())
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "intent",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "intent": {"type": "string", "enum": ["chat", "tool", "clarify", "multi"]},
                    "tool": {"type": ["string", "null"], "enum": tool_enum + [None]},
                    "args": {"type": "object"},
                    "confidence": {"type": "number"},
                    "needs_clarification": {"type": "boolean"},
                    "clarification_question": {"type": ["string", "null"]},
                    "references": {"type": "array", "items": {"type": "string"}},
                    "reasoning": {"type": "string"},
                },
                "required": ["intent", "tool", "confidence"],
                "additionalProperties": False,
            },
        },
    }

    try:
        raw = llm_backend.direct(
            llm_model,
            _RESOLVER_SYSTEM_PROMPT,
            user_prompt,
            timeout_sec=timeout_sec,
            num_ctx=CHAT_CONTEXT_TOKENS,
            max_tokens=256,
            temperature=0.0,
            response_format=response_format,
        )
    except Exception as exc:  # noqa: BLE001 - resolver must never break the reply
        debug_log(f"intent_resolver: structured call failed: {exc}", "intent")
        raw = None
    if not raw:
        # Fallback without structured output (Ollama or servers that reject
        # json_schema). The server-side validator still rejects invented tools.
        try:
            raw = llm_backend.direct(
                llm_model,
                _RESOLVER_SYSTEM_PROMPT,
                user_prompt,
                timeout_sec=timeout_sec,
                num_ctx=CHAT_CONTEXT_TOKENS,
                max_tokens=256,
                temperature=0.0,
            )
        except Exception as exc:  # noqa: BLE001
            debug_log(f"intent_resolver: plain call failed: {exc}", "intent")
            return None

    if not raw:
        debug_log("intent_resolver: empty LLM response", "intent")
        return None

    payload = parse_intent_json(raw)
    if payload is None:
        debug_log("intent_resolver: invalid JSON", "intent")
        return None

    try:
        intent = intent_from_payload(payload)
    except Exception as exc:  # noqa: BLE001
        debug_log(f"intent_resolver: invalid payload: {exc}", "intent")
        return None

    ok, error, intent = validate_intent(
        intent, {name: spec.get("inputSchema", {}) for name, spec in catalog.items()},
        allow_clarification=True,
    )
    if not ok:
        debug_log(
            f"intent_resolver: validation failed ({error}) tool={intent.tool!r}",
            "intent",
        )
        return None

    # Safety guard: webSearch must be an explicit information request.
    # Without it, short social/ambiguous turns can be misrouted to the web.
    if intent.tool == "webSearch" and not _web_search_needed(query):
        debug_log("intent_resolver: rejecting webSearch without explicit info need", "intent")
        intent = Intent(
            kind="chat",
            tool=None,
            args={},
            confidence=max(intent.confidence, confidence_threshold),
            needs_clarification=False,
            clarification_question=None,
            references=intent.references,
            reasoning="webSearch requires an explicit information request",
            source=intent.source,
        )
        return intent

    if intent.needs_clarification or intent.confidence < confidence_threshold:
        # A low-confidence tool call is never executed; the caller decides
        # whether to ask or fall back. Returning the intent lets the caller
        # prefer clarification, but the engine may also fall back.
        debug_log(
            f"intent_resolver: low confidence/clarification "
            f"({intent.confidence:.2f}, tool={intent.tool})",
            "intent",
        )
        if intent.needs_clarification and intent.clarification_question:
            return intent
        if intent.confidence < confidence_threshold:
            return None
        return intent

    debug_log(
        f"intent_resolver: tool={intent.tool} confidence={intent.confidence:.2f} "
        f"elapsed={time.monotonic() - started:.2f}s",
        "intent",
    )
    return intent