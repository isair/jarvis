"""Coreference resolution from prior tool results and dialogue entities."""

from __future__ import annotations

import re
from typing import Iterable

# Entity keywords used to bind pronouns/implicit references to prior results.
_ENTITY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ram", ("ram", "arbeitsspeicher", "memory", "speicher", "davon")),
    ("cpu", ("cpu", "prozessor", "prozesse", "laufwerke")),
    ("disk", ("disk", "platte", "speicherplatz", "platz", "laufwerk")),
    ("temperature", ("temperatur", "warm", "heiß", "heisst")),
    ("time", ("zeit", "uhr", "spät", "wann")),
    ("weather", ("wetter", "regen", "schnee", "temperatur")),
    ("volume", ("lautstärke", "lautstaerke", "ton", "volume", "lauter", "leiser", "davon")),
    ("light", ("licht", "hell", "dunkel", "dimmen", "gemütlich", "gemuetlich", "hintergrund")),
)

_REFERENCE_RE = re.compile(
    r"\b(?:das|es|davon|daraus|darauf|davor|deren|diese|dieser|dieses|"
    r"diesem|diesen|dieser|solche|solcher|solches|noch\s+mehr|weiter|"
    r"damit|dafür|darauf|danach|davon)\b",
    re.IGNORECASE,
)

_QUESTION_RE = re.compile(r"\b(?:und|was|wie|wo|wer|wann|warum|welch|can|what|how|which|where|when|why)\b", re.IGNORECASE)


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").casefold()).strip()


def _structured_value(value):
    if isinstance(value, dict):
        # Prefer human-readable keys, then sorted scalars.
        for key in ("answer", "value", "text", "reply", "result"):
            if key in value:
                return value[key]
        scalars = {k: v for k, v in value.items() if isinstance(v, (str, int, float, bool))}
        if scalars:
            return scalars
    return value


def _entities_in_text(text: str) -> set[str]:
    lowered = _normalise(text)
    found = set()
    for entity, keywords in _ENTITY_KEYWORDS:
        if any(re.search(rf"\b{re.escape(keyword)}\b", lowered) for keyword in keywords):
            found.add(entity)
    return found


def summarize_structured_results(messages: Iterable[dict]) -> dict[str, str]:
    """Build a compact summary of recent tool results keyed by entity.

    The result is meant to be appended to the resolver prompt/context so the
    model can resolve pronouns without re-reading full tool payloads.
    """
    summary: dict[str, str] = {}
    for message in messages:
        # Only prior tool results are context. Current user text is passed
        # separately as the query; treating it as a tool result would leak
        # the question itself into the summary (and defeat reference checks).
        if message.get("role") != "tool":
            continue
        tool_name = message.get("tool_name") or "tool"
        structured = message.get("structured")
        if not isinstance(structured, dict):
            # Fall back to a small extraction from text for old tool turns.
            content = str(message.get("content", ""))
            if not content:
                continue
            # Common deterministic tool formats: "RAM: 51.9% ..." etc.
            metric = None
            lowered = content.casefold()
            for entity, keywords in _ENTITY_KEYWORDS:
                if any(re.search(rf"\b{re.escape(keyword)}\b", lowered) for keyword in keywords):
                    metric = entity
                    break
            if metric is None:
                continue
            summary.setdefault(metric, f"{tool_name}: {content[:300]}")
            continue
        for entity in _entities_in_text(" ".join(str(v) for v in structured.values())):
            summary[entity] = f"{tool_name}: {_structured_value(structured)}"
        # If the structured payload names a metric explicitly, use it too.
        metric = structured.get("metric") or structured.get("entity") or structured.get("name")
        if isinstance(metric, str) and metric:
            summary.setdefault(metric, f"{tool_name}: {_structured_value(structured)}")
    return summary


def has_reference_cue(text: str) -> bool:
    """True when the query uses a pronoun/implicit reference or follow-up cue."""
    return bool(_REFERENCE_RE.search(_normalise(text)))


# A bare "es"/"das" can be an object in a command ("Mach es lauter"), not a
# follow-up reference. Require a continuation cue before overriding a router
# hit with the resolver.
_FOLLOWUP_RE = re.compile(
    r"\b(?:und|davon|daraus|darauf|davor|damit|danach|dann)\b|\?",
    re.IGNORECASE,
)


def is_followup_reference(text: str) -> bool:
    return bool(_FOLLOWUP_RE.search(_normalise(text)))


def entity_from_text(text: str) -> Optional[str]:
    """Return the first known entity mentioned in text (e.g. 'ram')."""
    entities = _entities_in_text(text or "")
    return next(iter(entities)) if entities else None


def resolve_references(
    query: str,
    recent_messages: list[dict],
    *,
    min_recent_turns: int = 2,
) -> dict[str, str]:
    """Return entity -> prior context relevant to an implicit follow-up.

    Only returns entries when the query contains a pronoun/implicit cue or a
    follow-up question, and when the recent messages contain tool results.
    The caller should merge these into the intent args/context; the resolver
    itself remains the authority for the final tool/args.
    """
    if not recent_messages:
        return {}
    lowered = _normalise(query)
    has_reference = bool(_REFERENCE_RE.search(lowered)) or bool(_QUESTION_RE.search(lowered))
    if not has_reference:
        # Pure explicit questions do not need reference injection; the resolver
        # can see the dialogue anyway. Keeping this conservative avoids injecting
        # stale entities into unrelated queries.
        return {}

    summary = summarize_structured_results(recent_messages[-8:])
    if not summary:
        return {}

    # If the query explicitly names an entity, prefer that entity; otherwise
    # include entities mentioned in the immediate prior turn/tool results.
    explicit = _entities_in_text(lowered)
    if explicit:
        return {key: value for key, value in summary.items() if key in explicit}
    return summary