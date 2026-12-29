"""Deterministic intent routing for common voice commands.

This module replaces the LLM intent judge/tool router for everyday requests.
It uses exact phrases, German/English keyword variants and small regular
expressions. A match produces either a ready-to-say reply or a builtin tool
call; anything unmatched returns ``None`` so the chat model can handle it.
No LLM call is made for a deterministic match.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

from ..tools.registry import BUILTIN_TOOLS


@dataclass(frozen=True)
class DeterministicRoute:
    tool: Optional[str]
    args: Dict[str, Any]
    reply: Optional[str] = None


# German/English phrase variants. Order matters: specific commands first.
_RULES: tuple[tuple[str, str, Dict[str, Any]], ...] = (
    # RAM / memory
    (r"wie (?:viel viel )?(?:ram|arbeitsspeicher|speicher)|ram (?:ist|belegt|verbraucht)|"
     r"working set|how much (?:ram|memory|ram usage)|memory usage",
     "getSystemStats", {"metric": "ram"}),
    # CPU
    (r"wie viel (?:cpu|prozessor|cpu auslastung|cpu belastung)|"
     r"cpu (?:auslastung|belastung|verbrauch)|prozessor (?:auslastung|belastung)|"
     r"how much (?:cpu|cpu usage)|cpu usage",
     "getSystemStats", {"metric": "cpu"}),
    # Temperature
    (r"wie warm ist mein pc|cpu temperatur|temperatur am pc|"
     r"wie heiß ist mein pc|temperature (?:of|in) (?:my )?pc|pc temperature",
     "getSystemStats", {"metric": "temperature"}),
    # Disk
    (r"wie viel (?:platz|speicherplatz|festplatte|laufwerksplatz)|"
     r"freier speicher|disk (?:space|usage|free)|disk space",
     "getSystemStats", {"metric": "disk"}),
    # Processes / programs
    (r"welche (?:programme|prozesse) laufen|laufen gerade|"
     r"what (?:programs|processes) are running|running processes",
     "getSystemStats", {"metric": "processes"}),
    # Time
    (r"wie spät ist es|was ist die uhrzeit|was ist die zeit|"
     r"welche uhrzeit|wie viel uhr ist es|what time is it|"
     r"what.s the time|what is the date",
     "getTime", {}),
    # Volume
    (r"wie laut ist (?:es|die lautstärke)|lautstärke (?:abfragen|anzeigen)|"
     r"volume (?:check|status)|how loud is it",
     "setVolume", {"action": "get"}),
    # Noun-first phrasings: "Lautstärke auf Maximum", "Ton auf 50 Prozent".
    (r"(?:lautstärke|volume|sound|ton|audio)\s+(?:auf|sur)\s*"
     r"(?:maximum|max|voll|100)\s*(?:prozent|%)?",
     "setVolume", {"action": "set", "percent": 100}),
    (r"(?:lautstärke|volume|sound|ton|audio)\s+(?:auf|sur)\s*"
     r"(?:minimum|min|null|stumm|stummschalten|aus|off)\b",
     "setVolume", {"action": "set", "percent": 0}),
    (r"(?:lautstärke|volume|sound|ton|audio)\s+(?:auf|sur)\s*"
     r"(\d{1,3})\s*(?:prozent|%)?",
     "setVolume", {"action": "set"}),
    # Verb-first phrasings, including the truncated "Stell" (not "Stelle").
    (r"(?:erhöhe|stell|mach|setze|stelle|auf)\s+(?:die\s+)?"
     r"(?:lautstärke|volume|sound|ton|audio)\s+(?:auf|sur)\s*"
     r"(?:maximum|max|voll|100)\s*(?:prozent|%)?",
     "setVolume", {"action": "set", "percent": 100}),
    (r"(?:erhöhe|stell|mach|setze|stelle|auf)\s+(?:die\s+)?"
     r"(?:lautstärke|volume|sound|ton|audio)\s+(?:auf|sur)\s*"
     r"(?:minimum|min|null|stumm|stummschalten|aus|off)\b",
     "setVolume", {"action": "set", "percent": 0}),
    (r"(?:erhöhe|stell|mach|setze|stelle|auf)\s+(?:die\s+)?"
     r"(?:lautstärke|volume|sound|ton|audio)\s+(?:auf|sur)\s*"
     r"(\d{1,3})\s*(?:prozent|%)?",
     "setVolume", {"action": "set"}),
    (r"(?:schalte|stell|mach|setze|stelle)\s+(?:den\s+)?"
     r"(?:ton|audio|sound)\s+(?:stumm|aus|off|mute|silence)\b",
     "setVolume", {"action": "set", "percent": 0}),
    # Down before up: "Mach den Ton leiser" must not match the generic
    # "mach ... lautstärke" up-rule. Down-specific verbs only.
    (r"(?:verringere|reduziere|decrease|quieter|turn it down|runter|soften)\s*"
     r".*(?:lautstärke|volume|sound|ton|audio)|"
     r"(?:mach|stell|setze|stelle)\s+(?:die\s+)?(?:den\s+)?"
     r"(?:lautstärke|volume|sound|ton|audio)\s+"
     r"(?:leiser|quieter|runter|soft)|"
     r"(?:^|\s)(?:leiser|quieter|runter|soften)(?:$|[,\s])",
     "setVolume", {"action": "down"}),
    (r"(?:erhöhe|erhoehe|increase|louder|turn it up)\s*"
     r".*(?:lautstärke|volume|sound|ton|audio)|"
     r"(?:mach|stell|setze|stelle)\s+(?:die\s+)?(?:den\s+)?"
     r"(?:lautstärke|volume|sound|ton|audio)\s+"
     r"(?:lauter|louder|volle)|"
     r"(?:^|\s)(?:lauter|louder)(?:$|[,\s])",
     "setVolume", {"action": "up"}),
    # Firefox / app launch
    (r"(?:öffne|starte|start|launch|open)\s+(?:den )?(?:firefox|browser)|"
     r"firefox (?:öffnen|starten|start|launch|open)",
     "launchApp", {"app": "firefox"}),
    # Home Assistant light
    (r"(?:mach|schalte|stell|turn|switch).*licht.*(?:an|ein|on)|"
     r"licht (?:an|ein|on)|(?:turn|switch) (?:the )?light on",
     "setLight", {"action": "on"}),
    (r"(?:mach|schalte|stell|turn|switch).*licht.*(?:aus|out|off)|"
     r"licht (?:aus|out|off)|(?:turn|switch) (?:the )?light off",
     "setLight", {"action": "off"}),
    (r"(?:mach|schalte|stell|turn|switch).*licht.*(?:um|toggle)|"
     r"licht (?:um|toggle)|(?:turn|switch) (?:the )?light toggle",
     "setLight", {"action": "toggle"}),
)


_IDENTITY_REPLIES = {
    "name": (
        "Ich bin Jarvis.",
        "I'm Jarvis.",
    ),
    "capabilities": (
        "Ich kann Systemwerte ablesen, Programme starten, Lautstärke und Licht "
        "steuern, Wetter und Zeit abrufen und mit dir sprechen. Bei komplexeren "
        "Fragen kann ich mich auf das Internet oder auf gespeicherte Informationen "
        "beziehen, soweit verfügbar.",
        "I can read system stats, launch apps, control volume and lights, check "
        "weather and time, and talk with you. For more complex questions I can "
        "use the web or saved information when available.",
    ),
}


def _normalise(text: str) -> str:
    text = (text or "").casefold().strip()
    text = re.sub(r"[!?.,;:]+$", "", text)
    return re.sub(r"\s+", " ", text)


def _extract_place(text: str) -> Optional[str]:
    """Extract a named place for weather/time questions (deterministic).

    Case-insensitive so lowercase ASR output works, while common
    non-place words like "Nähe" are rejected.
    """
    patterns = (
        r"\bin(?: der| dem| der| eine| einem)?\s+([A-Za-zÄÖÜäöüß\-]*(?:\s+[A-Z][A-Za-zÄÖÜäöüß\-]*){0,3})",
        r"\bfor\s+([A-Za-z.'\-]*(?:\s+[A-Z][A-Za-z.'\-]*){0,3})",
        r"\bto\s+([A-Za-z.'\-]*(?:\s+[A-Z][A-Za-z.'\-]*){0,3})",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        place = match.group(1).strip(" ?.,!;:")
        place = re.sub(r"\b(jetzt|heute|morgen|aktuell|bitte|mal|rage|woher)\b.*$", "", place, flags=re.I)
        place = place.strip(" ?.,!;:")
        if place and len(place) >= 2 and place.casefold() not in {
            "nähe", "naehe", "near", "umgebung", "environment",
        }:
            return place
    return None


def _volume_percent(text: str) -> Optional[int]:
    lowered = (text or "").casefold()
    if re.search(r"\b(?:maximum|max|voll|volll)\b", lowered):
        return 100
    if re.search(r"\b(?:minimum|min|null|stumm|stummschalten|aus|off)\b", lowered):
        return 0
    match = re.search(r"(\d{1,3})\s*(?:prozent|%)?", lowered)
    if not match:
        return None
    try:
        return max(0, min(100, int(match.group(1))))
    except ValueError:
        return None


_FUNCTION_WORDS = frozenset({
    "und", "oder", "aber", "denk", "bitte", "mal", "also", "na", "so", "halt",
    "weil", "dass", "ich", "du", "er", "sie", "es", "was", "wie", "wo", "wer",
    "wann", "warum", "welcher", "welche", "welches", "der", "die", "das",
    "den", "dem", "des", "ein", "eine", "einen", "einem", "einer", "mir",
    "mich", "mein", "meine", "meinen", "meinem", "meiner", "habe", "hast",
    "ist", "sind", "werde", "werden", "kann", "könne", "können", "muss",
    "müssen", "will", "willst", "möchte", "möchten", "the", "a", "an", "is",
    "are", "do", "does", "can", "could", "would", "should", "my", "your",
    "i", "you", "it", "this", "that", "what", "why", "how", "where", "when",
    "who", "which",
})

# Short, complete utterances that must not be treated as fragments just
# because they are one or two words long. Commands are also covered by
# route_deterministic; this set keeps conversational answers and single-word
# system queries out of the clarification path.
_COMPLETE_SHORT = frozenset({
    "ja", "nein", "doch", "genau", "stimmt", "okay", "ok", "jep",
    "danke", "danke schoen", "vielen dank", "thx", "thanks", "bitte",
    "hallo", "hi", "hey", "hello", "guten tag", "guten morgen", "guten abend",
    "moin", "servus", "tschuess", "bye", "goodbye", "auf wiedersehen",
    "ram", "arbeitsspeicher", "memory", "speicher", "cpu", "prozessor",
    "disk", "platte", "speicherplatz", "laufwerke", "temperatur", "prozesse",
    "programme", "uhr", "zeit", "wetter", "weather", "forecast",
    "temperature", "jarvis", "hilfe", "help",
    "start", "stopp", "stop", "lauter", "leiser", "an", "aus", "ein",
    # Context-dependent one-word replies must reach the chat model with the
    # recent dialogue instead of being rejected as fragments (Phase 67).
    "also", "warum", "was denn", "wie denn",
})

_IDENTITY_RE = re.compile(
    r"(?:wie ist (?:dein|dir|euer) name|wer bist du|wie heißt du|wie heisst du|"
    r"wie ist dein name|bist du jarvis|are you jarvis|who (?:are|is) you|"
    r"what(?:'s| is) your name|what is your name|were du jarvis)",
    re.IGNORECASE,
)


def _looks_english(text: str) -> bool:
    return bool(re.search(
        r"\b(who|what|your|you|are|is|name|do|does|can|explain|about)\b",
        text or "",
        re.IGNORECASE,
    )) and not re.search(
        r"(?:ich|mir|mein|meine|dein|deine|wer|bist|heißt|heisst|kannst)",
        text or "",
        re.IGNORECASE,
    )


def _identity_reply(text: str) -> Optional[str]:
    """Return a fixed self-identification answer, or None.

    Identity questions never use memory, the planner or the chat model: old
    greetings or stored user facts must not change who the assistant says it
    is. Jarvis is the product name, independent of the configured wake word.
    """
    if not _IDENTITY_RE.search(text or ""):
        return None
    if _looks_english(text):
        return "I'm Jarvis."
    return "Ich bin Jarvis."


_FILLER_WORDS = frozenset({"äh", "ähm", "hm", "hmm", "oh", "bah", "pff", "mhm"})


def transcript_is_unreliable(text: str) -> bool:
    """Conservative heuristic for empty, filler-only or noise-like transcripts.

    Vosk does not expose a calibrated confidence for every backend, so this
    deliberately flags only unambiguous unusable input.  It never invents a
    percentage and never replaces the transcript.
    """
    normalised = _normalise(text)
    if not normalised:
        return True
    words = normalised.split()
    if not words:
        return True
    if all(word in _FILLER_WORDS for word in words):
        return True
    if len(words) >= 3 and len(set(words)) == 1:
        return True
    alphanumeric = sum(character.isalnum() for character in normalised)
    if alphanumeric == 0:
        return True
    if (len(normalised) - alphanumeric) / len(normalised) > 0.65:
        return True
    return False


def clarification_reply(text: str) -> str:
    """Short clarification for incomplete or ambiguous input."""
    if _looks_english(text):
        return "I didn't quite understand that. Could you clarify what you need?"
    return "Das habe ich nicht ganz verstanden. Kannst du die Anfrage präzisieren?"


_QUANTITY_FRAGMENTS = frozenset({
    "wie viel", "wie viele", "wie hoch", "wie lange", "wie warm",
    "wie schnell", "was ist", "was sind", "wer ist", "wo ist",
})
_QUANTITY_NOUN_RE = re.compile(
    r"^(?:wie viel|wie viele)\s+(?:ram|arbeitsspeicher|memory|cpu|"
    r"speicherplatz|platz|storage|disk|laufwerk|speicher|festplatte|"
    r"zeit|temperatur|netzwerk|bandbreite)$",
    re.IGNORECASE,
)


def is_incomplete_input(text: str) -> bool:
    """True for fragments that cannot be turned into a complete request.

    The check is deliberately conservative and runs before any LLM, tool
    selection or planner call. It only rejects fragments (subordinate
    clauses, dangling conjunctions/prepositions, function-word-only input
    and very short unknown words); complete short commands and answers pass
    through to the normal routing.
    """
    normalised = _normalise(text)
    if not normalised:
        return True
    if _identity_reply(text) is not None:
        return False
    # Complete short utterances (including context-dependent one-word replies)
    # are valid input, not fragments. Check before the function-word rule so
    # words like "also"/"warum" are not rejected when they continue a dialogue.
    if normalised in _COMPLETE_SHORT:
        return False
    words = normalised.split()
    if not words:
        return True
    if all(word in _FUNCTION_WORDS for word in words):
        return True
    if re.search(
        r"\b(?:und|oder|aber|mit|für|for|von|bei|nach|zur|zum|an|in|auf|aus|"
        r"wie|was|wo|wer|wann|warum|den|dem|des)\s*$",
        normalised,
    ):
        return True
    if len(words) == 1:
        return normalised not in _COMPLETE_SHORT
    if len(words) <= 3 and re.match(
        r"^(?:wenn|weil|dass|denk|bitte|mal|also|na|so|halt)\b", normalised
    ):
        return True
    if normalised in _QUANTITY_FRAGMENTS:
        return True
    if _QUANTITY_NOUN_RE.fullmatch(normalised):
        return True
    return False


_ARITHMETIC_PREFIX_RE = re.compile(
    r"^(?:was ist|was ergibt|berechne(?: mich)?|calculate|calc)\s+(.+?)$",
    re.IGNORECASE,
)
_ARITHMETIC_ALLOWED_RE = re.compile(r"^[\d\s.+\-*/%()]+$")
_MAX_ARITHMETIC_LENGTH = 200
_MAX_ABS_VALUE = 1e100
_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)


def _extract_arithmetic_expression(text: str) -> Optional[str]:
    candidate = (text or "").strip()
    if candidate.endswith("?"):
        candidate = candidate[:-1].rstrip()
    prefix = _ARITHMETIC_PREFIX_RE.match(candidate)
    if prefix:
        candidate = prefix.group(1).strip()
    if not candidate or len(candidate) > _MAX_ARITHMETIC_LENGTH:
        return None
    if not _ARITHMETIC_ALLOWED_RE.fullmatch(candidate):
        return None
    if not re.search(r"[+\-*/%]", candidate):
        return None
    return candidate


def _evaluate_arithmetic(expression: str) -> Optional[float]:
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError):
        return None

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("unsupported constant")
            if abs(value) > _MAX_ABS_VALUE:
                raise ValueError("constant too large")
            return value
        if isinstance(node, ast.BinOp) and isinstance(node.op, _ALLOWED_BINOPS):
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Add):
                result = left + right
            elif isinstance(node.op, ast.Sub):
                result = left - right
            elif isinstance(node.op, ast.Mult):
                result = left * right
            elif isinstance(node.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError
                result = left / right
            elif isinstance(node.op, ast.FloorDiv):
                if right == 0:
                    raise ZeroDivisionError
                result = left // right
            else:
                if right == 0:
                    raise ZeroDivisionError
                result = left % right
            if isinstance(result, complex) or abs(result) > _MAX_ABS_VALUE:
                raise ValueError("result too large")
            return result
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        raise ValueError("unsupported expression")

    try:
        result = evaluate(tree)
    except Exception:
        return None
    if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
        return None
    return result


def _format_arithmetic(value: float) -> str:
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e16:
        return str(int(value))
    return f"{value:.12g}"


_GERMAN_SIMPLE_NUMBERS = {
    "null": 0, "eins": 1, "ein": 1, "eine": 1, "zwei": 2, "drei": 3,
    "vier": 4, "fünf": 5, "fuenf": 5, "sechs": 6, "sieben": 7,
    "acht": 8, "neun": 9, "zehn": 10, "elf": 11, "zwölf": 12,
    "zwoelf": 12, "dreizehn": 13, "vierzehn": 14, "fünfzehn": 15,
    "fuenfzehn": 15, "sechzehn": 16, "siebzehn": 17, "achtzehn": 18,
    "neunzehn": 19,
}
_GERMAN_TENS = {
    "zwanzig": 20, "dreißig": 30, "dreissig": 30, "vierzig": 40,
    "fünfzig": 50, "fuenfzig": 50, "sechzig": 60, "siebzig": 70,
    "achtzig": 80, "neunzig": 90,
}
_GERMAN_OPERATOR_WORDS = {
    "plus": "+", "minus": "-", "mal": "*", "geteilt": "/", "durch": "/",
}
_GERMAN_MATH_PREFIX_RE = re.compile(
    r"^(?:was ist|wie viel ist|rechne(?: mich)?|berechne(?: mich)?|calculate|calc)\s+",
    re.IGNORECASE,
)


def _german_number_to_int(token: str) -> Optional[int]:
    token = token.casefold()
    if token in _GERMAN_SIMPLE_NUMBERS:
        return _GERMAN_SIMPLE_NUMBERS[token]
    if token in _GERMAN_TENS:
        return _GERMAN_TENS[token]
    if token == "hundert":
        return 100
    if token == "tausend":
        return 1000
    if token.endswith("hundert") and len(token) > len("hundert"):
        prefix = token[: -len("hundert")]
        if prefix in _GERMAN_SIMPLE_NUMBERS and _GERMAN_SIMPLE_NUMBERS[prefix] <= 9:
            return _GERMAN_SIMPLE_NUMBERS[prefix] * 100
    if token.endswith("tausend") and len(token) > len("tausend"):
        prefix = token[: -len("tausend")]
        if prefix in _GERMAN_SIMPLE_NUMBERS and _GERMAN_SIMPLE_NUMBERS[prefix] <= 9:
            return _GERMAN_SIMPLE_NUMBERS[prefix] * 1000
    if "und" in token:
        lower, _, upper = token.partition("und")
        lower_value = _GERMAN_SIMPLE_NUMBERS.get(lower)
        upper_value = _GERMAN_TENS.get(upper)
        if lower_value is not None and upper_value is not None:
            return upper_value + lower_value
    return None


def _extract_german_arithmetic_expression(text: str) -> Optional[str]:
    """Extract a German number-word arithmetic expression, if it is complete."""
    candidate = (text or "").strip()
    if candidate.endswith("?"):
        candidate = candidate[:-1].rstrip()
    prefix = _GERMAN_MATH_PREFIX_RE.match(candidate)
    if prefix:
        candidate = candidate[prefix.end():].strip()
    if not candidate or len(candidate) > _MAX_ARITHMETIC_LENGTH:
        return None
    # "geteilt durch" is a two-token operator; normalize it before splitting.
    candidate = re.sub(r"\bgeteilt\s+durch\b", " / ", candidate, flags=re.IGNORECASE)
    tokens = candidate.casefold().split()
    if not tokens:
        return None
    output: list[str] = []
    for token in tokens:
        if token in _GERMAN_OPERATOR_WORDS:
            output.append(_GERMAN_OPERATOR_WORDS[token])
            continue
        # Accept plain digit tokens mixed with word operators, e.g.
        # "800 mal 6" or "was ist 25 plus 37" (Phase 64).
        if re.fullmatch(r"-?\d+(?:\.\d+)?", token):
            output.append(token)
            continue
        value = _german_number_to_int(token)
        if value is None:
            return None
        output.append(str(value))
    expression = " ".join(output)
    if not _ARITHMETIC_ALLOWED_RE.fullmatch(expression):
        return None
    if not re.search(r"[+\-*/%]", expression):
        return None
    return expression


def arithmetic_clarification(text: str) -> Optional[str]:
    """Ask for a complete calculation when math-like text is ambiguous."""
    if arithmetic_reply(text) is not None:
        return None
    normalised = _normalise(text)
    if not re.search(r"\b(?:mal|plus|minus|geteilt|durch)\b", normalised):
        return None
    if not re.search(
        r"\d|\b(?:eins|zwei|drei|vier|fünf|fuenf|sechs|sieben|acht|neun|zehn|"
        r"elf|zwölf|zwoelf)\b",
        normalised,
        re.IGNORECASE,
    ):
        return None
    if re.search(
        r"\b(?:apfel|apfels|haus|auto|kauf|kaufen|zeichnen|malen|laufen|gehen|"
        r"schlafen|essen|trinken|arbeiten|lernen|spielen|singen|lesen|schreiben|"
        r"fahren|fliegen|schwimmen|kochen|putzen|waschen|verkaufen)\b",
        normalised,
        re.IGNORECASE,
    ):
        return None
    if len(normalised.split()) > 12:
        return None
    return ("Meinst du eine Rechnung? Sag mir die Zahlen und das Zeichen, "
            "zum Beispiel zwei mal drei.")


def arithmetic_reply(text: str) -> Optional[str]:
    """Return a deterministic answer for simple arithmetic expressions."""
    expression = (_extract_arithmetic_expression(text)
                  or _extract_german_arithmetic_expression(text))
    if expression is None:
        return None
    value = _evaluate_arithmetic(expression)
    if value is None:
        return None
    return f"{expression} ist {_format_arithmetic(value)}."


def looks_reply_only(text: str) -> bool:
    """True when a request expects a direct answer and no tool execution.

    Used to skip router/planner/memory work for explanation and chat
    requests. Deterministic commands (system stats, time, weather, app
    launch, volume, lights) are checked by route_deterministic first, so
    they are never misclassified here.

    Phase 28: broadened to cover normal conversational questions, so that
    free-form chat never falls through to tool selection (which previously
    picked ``stop`` / ``toolSearchTool`` for ordinary questions).
    """
    normalised = _normalise(text)
    if not normalised:
        return False
    # Explicit explanation / description / why / how questions.
    if re.search(
        r"\b(?:erklär\w*|explain\w*|describe\w*|beschreib\w*|"
        r"warum|wie funktioniert|why|how does|how do|was ist|was sind|"
        r"was bedeutet|what is|what are|what does)\b",
        normalised,
        re.IGNORECASE,
    ):
        return True
    # Conversational requests that need no tool.
    if re.search(
        r"\b(?:erzähl\w*|tell me|stell mir|frag mich|frag mich|"
        r"lass uns|let'?s|lass uns über|sprechen (?:über|wir)|"
        r"hilf mir|help me|was soll ich|was hältst du|was denkst du|"
        r"was denkst|what do you think|what should i|"
        r"schwierige frage|interesting fact|interessanter fakt|"
        r"gedicht|poem|auswendig|memoris|"
        r"idee|idea|meinung|opinion)\b",
        normalised,
        re.IGNORECASE,
    ):
        return True
    # Imperative chat starters that are not system commands.
    if re.search(
        r"^(?:erzähl|erzähle|stell|sag|sage|gib|zeig|zeige|"
        r"tell|say|give|show|help|assist|lass)\b",
        normalised,
        re.IGNORECASE,
    ) and not re.search(
        r"\b(?:wetter|weather|cpu|ram|disk|zeit|uhrzeit|volume|lautstärke|"
        r"licht|light|firefox|programm|prozess|datei|file|timer|wecker)\b",
        normalised,
        re.IGNORECASE,
    ):
        return True
    return False


_SYSTEM_METRIC_QUESTION_RE = re.compile(
    r"\b(?:wie viel|wie hoch|wie voll|wie groß|wie lang|viel speicher|"
    r"systemstatus|system status|status)\b",
    re.IGNORECASE,
)
_DISK_TERMS = (
    "speicherplatz", "platz", "festplatte", "laufwerk", "disk",
    "diskspace", "storage", "laufwerke",
)
_RAM_TERMS = ("ram", "arbeitsspeicher", "working memory", "working set", "memory")
_CPU_TERMS = ("cpu", "prozessor", "auslastung", "belastung")
_AVAILABILITY_TERMS = (
    "frei", "verfügbar", "verfuegbar", "noch", "da", "zur verfügung",
    "zur verfuegung", "verfügbar",
)
_USAGE_TERMS = ("belegt", "verbraucht", "auslastung", "belastung", "usage", "used")


def _classify_system_stat(text: str) -> Optional[DeterministicRoute]:
    """Classify local system-stat questions without brittle full-sentence rules.

    Bare "Speicher" is ambiguous between RAM and storage. It is treated as
    disk only when the wording asks about availability/remaining space or
    names a volume/platte; RAM/Arbeitsspeicher always wins when present.
    """
    normalised = _normalise(text).replace("-", " ")
    if not _SYSTEM_METRIC_QUESTION_RE.search(normalised):
        return None

    ram = any(term in normalised for term in _RAM_TERMS)
    disk = any(term in normalised for term in _DISK_TERMS)
    cpu = any(term in normalised for term in _CPU_TERMS)

    if "speicher" in normalised and not ram:
        if disk or any(term in normalised for term in _AVAILABILITY_TERMS):
            disk = True
    if "memory" in normalised and not disk and not cpu:
        ram = True

    if "systemstatus" in normalised or "system status" in normalised:
        return DeterministicRoute(tool="getSystemStats", args={"metric": "all"})
    if ram and disk:
        # Combined RAM + storage question: the aggregate tool reports both.
        return DeterministicRoute(tool="getSystemStats", args={"metric": "all"})
    if disk and not ram:
        return DeterministicRoute(tool="getSystemStats", args={"metric": "disk"})
    if ram and not disk:
        return DeterministicRoute(tool="getSystemStats", args={"metric": "ram"})
    if cpu:
        return DeterministicRoute(tool="getSystemStats", args={"metric": "cpu"})
    return None


def _classify_system_info(normalised: str) -> Optional[DeterministicRoute]:
    """Route detailed read-only system questions to getSystemInfo."""
    if not normalised:
        return None

    if re.search(
        r"\b(?:systeminfo|system info|system details|systeminformation)\b",
        normalised,
    ) or re.search(
        r"(?:wie sieht|alles über|informationen über) (?:mein )?(?:pc|system|computer)",
        normalised,
    ):
        return DeterministicRoute(tool="getSystemInfo", args={"metric": "all"})

    if (re.search(
        r"\b(?:cpu|prozessor)\b.{0,60}\b(?:modell|modellname|name|typ|typbezeichnung|takt|clock|speed)\b"
        r"|\b(?:modell|name|typ) (?:des )?(?:cpu|prozessor)\b"
        r"|\b(?:welcher|name von|modell von) (?:der )?(?:cpu|prozessor)\b",
        normalised,
    ) or "cpu-modell" in normalised):
        return DeterministicRoute(tool="getSystemInfo", args={"metric": "cpu"})

    if re.search(r"\b(?:gpu|grafikkarte|grafik)\b", normalised):
        return DeterministicRoute(tool="getSystemInfo", args={"metric": "gpu"})

    if re.search(
        r"\b(?:uptime|betriebszeit|seit wann (?:läuft|laeuft) der (?:rechner|computer)|"
        r"wie lange läuft der (?:rechner|computer))\b",
        normalised,
    ):
        return DeterministicRoute(tool="getSystemInfo", args={"metric": "system"})

    if re.search(r"\b(?:akku|batterie|battery)\b", normalised):
        return DeterministicRoute(tool="getSystemInfo", args={"metric": "system"})

    if re.search(
        r"\b(?:betriebssystem|distro|distribution|kernel|kde|plasma|desktop|"
        r"operating system|os version|welches system)\b",
        normalised,
    ):
        return DeterministicRoute(tool="getSystemInfo", args={"metric": "system"})

    if re.search(r"\b(?:dienste|services?|systemd)\b", normalised):
        return DeterministicRoute(tool="getSystemInfo", args={"metric": "services"})

    if (re.search(
        r"\b(?:installierte? (?:programme|apps?|anwendungen)|"
        r"(?:programme|apps?|anwendungen)\b[^.]{0,40}\binstalliert\b|"
        r"programme,? die installiert|"
        r"\b(?:apps?|programs?|applications?)\b[^.]{0,40}\binstalled\b|"
        r"installed programs?|installed apps)\b",
        normalised,
    ) and not re.search(r"\b(?:laufen|läuft|laeuft|running|prozesse|processes)\b", normalised)):
        return DeterministicRoute(tool="getSystemInfo", args={"metric": "apps"})

    if (re.search(
        r"\b(?:datenträger|datentraeger|partitions?|laufwerke|disks?|volumes?)\b",
        normalised,
    ) and not re.search(r"\b(?:frei|platz|speicherplatz|usage|free)\b", normalised)):
        return DeterministicRoute(tool="getSystemInfo", args={"metric": "disks"})

    if re.search(
        r"\b(?:netzwerk|network|ip[ -]?adresse|bandbreite|throughput|"
        r"netzwerkkarte|wlan|ethernet)\b",
        normalised,
    ):
        return DeterministicRoute(tool="getSystemInfo", args={"metric": "network"})

    return None


_KNOWLEDGE_QUESTION_RE = re.compile(
    r"^(?:was|wer|wann|wo|warum|wie|welche|welcher|welches)\b"
    r"|(?:\bwas ist (?:die|der|das|eine|ein)\b|\bwer (?:hat|schrieb|machte|ist)\b"
    r"|\bwann (?:war|ist)\b|\bwo (?:liegt|ist)\b"
    r"|\bwie funktioniert\b|\bwarum ist\b"
    r"|\bwas (?:soll|mache|machen|tue|tun)\b"
    r"|\bwas hältst\b|\bwas denkst\b)",
    re.IGNORECASE,
)
_KNOWLEDGE_EXCLUDE_RE = re.compile(
    r"\b(?:suche|such|google|online|im internet|preis|angebot|news|"
    r"aktuelle|öffne|starte|installiere|zeige|finde|look up|runterladen|"
    r"beste|wahrscheinlich|empfehl|rat|tipp|wetter|weather|forecast|"
    r"uhrzeit|datum|kalender)\b",
    re.IGNORECASE,
)
_KNOWLEDGE_IMPERATIVE_RE = re.compile(
    r"^(?:öffne|starte|start|launch|open|schalte|mach|setze|stelle|"
    r"erhöhe|verringere|lehre|programmiere|führ|führe)\b",
    re.IGNORECASE,
)


def looks_knowledge_chat(text: str) -> bool:
    """True for a direct factual question that needs the chat model, not tools.

    The deterministic router runs first, so system stats/time/weather still
    win. Explicit search/action/price/news phrasing is excluded so a
    knowledge fast path never suppresses a legitimate web or command lookup.
    """
    normalised = _normalise(text)
    if not normalised or _KNOWLEDGE_EXCLUDE_RE.search(normalised):
        return False
    if _KNOWLEDGE_IMPERATIVE_RE.match(normalised):
        return False
    return bool(_KNOWLEDGE_QUESTION_RE.search(normalised))


def route_deterministic(text: str, cfg: Any = None) -> Optional[DeterministicRoute]:
    """Return a deterministic route for *text*, or ``None``.

    ``cfg`` is accepted for future context but not required; the route is
    intentionally independent of model configuration so it can never load a
    model.
    """
    normalised = _normalise(text)
    if not normalised:
        return None

    # Identity questions are answered locally, without a tool and without
    # memory/context. The product name is always Jarvis, not the wake word.
    identity = _identity_reply(text)
    if identity is not None:
        return DeterministicRoute(tool=None, args={}, reply=identity)
    if re.search(
        r"(?:was kannst du|what can you do|was kann|what can|capabilities)",
        normalised,
    ):
        reply = _IDENTITY_REPLIES["capabilities"]
        return DeterministicRoute(
            tool=None, args={}, reply=reply[1] if _looks_english(text) else reply[0]
        )

    # System-stat questions are classified before the phrase rules so natural
    # variations ("wie viel speicher ist noch da", "wie hoch ist meine
    # cpu-auslastung") cannot fall through to memory/tool selection.
    system_stat = _classify_system_stat(text)
    if system_stat is not None:
        return system_stat

    for pattern, tool, args in _RULES:
        match = re.search(pattern, normalised)
        if not match:
            continue
        if tool == "getTime":
            place = _extract_place(text)
            return DeterministicRoute(tool=tool, args={"location": place} if place else {})
        if tool == "getWeather":
            return DeterministicRoute(tool=tool, args={"location": _extract_place(text)})
        if tool == "setVolume":
            if args.get("action") == "set":
                percent = args.get("percent")
                if percent is None:
                    percent = _volume_percent(text)
                if percent is None:
                    return None
                return DeterministicRoute(tool=tool, args={"action": "set", "percent": percent})
            return DeterministicRoute(tool=tool, args=dict(args))
        if tool == "launchApp":
            return DeterministicRoute(tool=tool, args={"app": "firefox"})
        if tool == "setLight":
            return DeterministicRoute(tool=tool, args=dict(args))
        if tool == "getSystemStats":
            return DeterministicRoute(tool=tool, args=dict(args))
        return DeterministicRoute(tool=tool, args=dict(args))

    system_info = _classify_system_info(normalised)
    if system_info is not None:
        return system_info

    # Bare metric names and common one-word system questions.
    bare = {
        "ram": "ram", "arbeitsspeicher": "ram", "memory": "ram",
        "speicher": "ram", "cpu": "cpu", "prozessor": "cpu",
        "disk": "disk", "platte": "disk", "speicherplatz": "disk",
        "laufwerke": "disk", "temperatur": "temperature",
        "prozesse": "processes", "programme": "processes",
        "uhr": None, "zeit": None, "wetter": None,
    }
    if normalised in bare:
        metric = bare[normalised]
        if metric is None:
            if normalised in {"uhr", "zeit"}:
                return DeterministicRoute(tool="getTime", args={})
            return DeterministicRoute(tool="getWeather", args={"location": ""})
        return DeterministicRoute(tool="getSystemStats", args={"metric": metric})

    # Weather is not in the main rule tuple (it needs the extracted location).
    # Include forecast/„wie wird es“ variants so they do not fall into the
    # general knowledge/chat path and skip the weather tool.
    if re.search(
        r"\bwetter\b|weather|\bwird es\b|\bwas wird es\b|forecast",
        normalised,
    ):
        return DeterministicRoute(tool="getWeather", args={"location": _extract_place(text)})

    return None

# ---------------------------------------------------------------------------
# Deterministic directedness/stop judge (replaces the LLM intent judge)
# ---------------------------------------------------------------------------

from .intent_judge import IntentJudgment


class DeterministicIntentJudge:
    """Decide whether an utterance is addressed to Jarvis without an LLM.

    It is intentionally conservative: only clear command/identity matches,
    a wake-word mention, or a meaningful hot-window follow-up are directed.
    Uncertain ambient speech is not directed. The listener's hot-window
    fallback still accepts a follow-up when this judge is inconclusive.
    """

    def __init__(self, cfg: Any = None) -> None:
        self.cfg = cfg
        self._last_failure_reason = ""

    @property
    def available(self) -> bool:
        return True

    @property
    def last_failure_reason(self) -> str:
        return self._last_failure_reason

    def judge(
        self,
        segments: list,
        wake_timestamp: Optional[float] = None,
        last_tts_text: str = "",
        last_tts_finish_time: float = 0.0,
        in_hot_window: bool = False,
        current_text: str = "",
    ) -> Optional[IntentJudgment]:
        current = (current_text or "").strip()
        if not current and segments:
            current = getattr(segments[-1], "text", "") or ""
        if not current:
            return None

        normalised = _normalise(current)
        route = route_deterministic(current, self.cfg)
        if route is not None:
            return IntentJudgment(
                directed=True,
                stop=False,
                confidence="high",
                reasoning="deterministic command/identity match",
                raw_response=current,
            )

        # Stop words are handled by the caller too, but a direct "stop"
        # during TTS must be recognised here.
        if normalised in {
            "stop", "stopp", "halt", "halt mal", "quiet", "shush", "silence",
            "enough", "shut up", "sei still",
        } or re.search(r"^(?:stop|stopp|halt|quiet|shush|silence|enough|shut up|sei still)\b", normalised):
            return IntentJudgment(
                directed=True, stop=True, confidence="high",
                reasoning="deterministic stop command", raw_response=current,
            )

        # Wake word in the current utterance: treat as addressed, unless the
        # speaker explicitly says they are talking to someone else.
        wake = str(getattr(self.cfg, "wake_word", "jarvis") or "jarvis").casefold()
        aliases = [str(a).casefold() for a in getattr(self.cfg, "wake_aliases", []) or []]
        mentioned = wake in normalised or any(a and a in normalised for a in aliases)
        if mentioned and not re.search(r"(?:nicht|not)\s+(?:du|dir|dich|you|your)", normalised):
            return IntentJudgment(
                directed=True, stop=False, confidence="medium",
                reasoning="wake word mention", raw_response=current,
            )

        if in_hot_window:
            # A meaningful follow-up: reject pure echo/TTS repetition and
            # disconnected fragments. This mirrors the old judge's hot rules
            # without a model.
            last = (last_tts_text or "").strip().casefold()
            current_norm = normalised
            if last and current_norm == last:
                return IntentJudgment(
                    directed=False, stop=False, confidence="medium",
                    reasoning="pure TTS echo", raw_response=current,
                )
            # Very short disconnected fragments are not automatically
            # follow-ups; require a question/request cue or a substantive reply.
            cue = re.search(
                r"(?:\?|bitte|mal|jetzt|danach|auch|und|nein|ja|ich|mein|meine|"
                r"der|die|das|den|dem|des|wie|was|wo|wer|wann|warum|welcher|"
                r"welche|welches|can|could|would|should|will|do|does|is|are|"
                r"the|a|an|my|your|please|thanks|thank)",
                current_norm,
            )
            word_count = len(current_norm.split())
            if word_count >= 3 or cue:
                return IntentJudgment(
                    directed=True, stop=False, confidence="medium",
                    reasoning="hot-window follow-up", raw_response=current,
                )
            return IntentJudgment(
                directed=False, stop=False, confidence="low",
                reasoning="ambiguous hot-window fragment", raw_response=current,
            )

        return IntentJudgment(
            directed=False, stop=False, confidence="low",
            reasoning="no deterministic match", raw_response=current,
        )
