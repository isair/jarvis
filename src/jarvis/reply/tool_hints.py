"""Conservative, deterministic hints for common single-intent questions.

The 0.5B chat model is not reliable at choosing a weather/time tool from a
long router catalogue, and the planner occasionally invents tool names.  For a
short, unambiguous weather or time question the engine can bypass both and
execute a plan with the registered tool directly.  The resolver still supplies
arguments (notably a place name) from the original request, so this is a routing
hint, not a replacement for argument resolution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_WEATHER = re.compile(
    r"\b(?:wetter|weather|forecast|wahrscheinlichkeit|regen|rain|schnee|snow"
    r"|temperatur|temperature|klima|climate)\b",
    re.IGNORECASE,
)
_TIME = re.compile(
    r"\b(?:uhrzeit|zeit|wie spät|what(?:'s| is)? the time|what time|welche zeit"
    r"|datum|date|kalender)\b",
    re.IGNORECASE,
)
_WEB_SEARCH = re.compile(
    r"^\s*(?:suche|such|search|look up|google|finde|find)\b"
    r"|^\s*(?:ich|mir)\s+(?:möchte|want)\s+(?:es|it)\s+(?:zu\s+)?(?:suchen|searching)\b"
    r"|\b(?:im internet|online|auf google)\b",
    re.IGNORECASE,
)
_LOCAL_INTENT = re.compile(
    r"\b(?:datei|dateien|dokument|dokumente|memory|gespeichert|meine|mein|"
    r"local|dateiordner|ordner)\b",
    re.IGNORECASE,
)
_MEMORY_INTENT = re.compile(
    r"\b(?:preferenz|preferenzen|memory|memories|diary|conversation|profile"
    r"|earlier|previously|told you|summarise|summarize|summary|erinnerung"
    r"|früher|bevor)\b",
    re.IGNORECASE,
)
# A place is named after an explicit preposition.  Proper nouns are normally
# capitalised by speech recognition; the lower-case fallback is deliberately
# limited to a small set of common city/country tokens so ordinary words such
# as "in der Nähe" are not mistaken for a location.
_PLACE = re.compile(
    r"\b(?:in|fur|for)\s+([A-Z][\w\-]+(?:\s+[A-Z][\w\-]+)*)"
)
_COMMON_PLACES = frozenset({
    "berlin", "wien", "zuerich", "munchen", "koeln", "arnhem", "amsterdam",
    "london", "tokyo", "paris", "munich", "vienna",
})


@dataclass(frozen=True)
class ToolHint:
    name: str
    step: str


def _extract_place(query: str) -> str | None:
    match = _PLACE.search(query)
    if match:
        return match.group(1).strip()
    # Lower-case common places, e.g. when speech recognition omits casing.
    alternatives = "|".join(
        re.escape(place) for place in sorted(_COMMON_PLACES, key=len, reverse=True)
    )
    match = re.search(rf"\b(?:in|fur|for)\s+({alternatives})\b", query, re.IGNORECASE)
    if match:
        return match.group(1)
    return None


def _mentions_place(query: str) -> bool:
    return _extract_place(query) is not None


def _multiple_places(query: str) -> bool:
    """Heuristic for lists such as ``London, Paris and Ankara``."""
    places = re.findall(r"\b(?:in|fur|for)\s+([A-Z][\w\-]+(?:\s+[A-Z][\w\-]+)*)", query)
    if len(places) > 1:
        return True
    capitals = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*", query)
    if "," in query and len(capitals) >= 2:
        return True
    if re.search(r"\b(?:und|and)\b", query, re.IGNORECASE) and len(capitals) >= 3:
        return True
    return False


def suggest_tool(query: str, available: set[str] | frozenset[str] | tuple[str, ...]) -> ToolHint | None:
    """Return one deterministic tool hint for a short, unambiguous query."""
    if not isinstance(query, str) or not query.strip():
        return None
    if len(query.split()) > 12:
        return None
    # A search/timer request is a different intent; let the web-search or
    # planner path handle it instead of forcing a weather/time tool.
    if _WEB_SEARCH.search(query) or re.search(r"\b(?:timer|wecker|countdown)\b", query, re.IGNORECASE):
        return None
    if _multiple_places(query):
        return None
    weather = bool(_WEATHER.search(query))
    time = bool(_TIME.search(query))
    if weather == time:
        # Both (multi-intent) or neither: the router/planner decides.
        return None

    weather = bool(_WEATHER.search(query))
    time = bool(_TIME.search(query))
    if weather == time:
        # Both (multi-intent) or neither: the router/planner decides.
        return None

    name = "getWeather" if weather else "getTime"
    if name not in available:
        return None
    place = _extract_place(query)
    if place:
        safe_place = place.replace("'", "").replace('"', "").strip()
        step = f"{name} location='{safe_place}'"
    else:
        step = name
    return ToolHint(name=name, step=step)


def suggest_web_search(query: str, available: set[str] | frozenset[str] | tuple[str, ...]) -> ToolHint | None:
    """Deterministic web search for short, explicit look-up requests."""
    if not isinstance(query, str) or not query.strip() or "webSearch" not in available:
        return None
    if len(query.split()) > 12:
        return None
    if not _WEB_SEARCH.search(query) or _LOCAL_INTENT.search(query) or _MEMORY_INTENT.search(query):
        return None
    distilled = re.sub(
        r"^\s*(?:suche|such|search|look up|google|finde|find)\b\s*",
        "",
        query.strip(),
        flags=re.IGNORECASE,
    )
    distilled = re.sub(
        r"\b(?:im internet|online|auf google)\b.*$",
        "",
        distilled,
        flags=re.IGNORECASE,
    ).strip(" ?.!")
    if not distilled:
        return None
    return ToolHint(name="webSearch", step=f"webSearch search_query='{distilled}'")