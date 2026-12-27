"""Deterministic intent routing for common voice commands.

This module replaces the LLM intent judge/tool router for everyday requests.
It uses exact phrases, German/English keyword variants and small regular
expressions. A match produces either a ready-to-say reply or a builtin tool
call; anything unmatched returns ``None`` so the chat model can handle it.
No LLM call is made for a deterministic match.
"""

from __future__ import annotations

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
    (r"wie spät ist es|was ist die uhrzeit|welche uhrzeit|"
     r"what time is it|what.s the time|what is the date",
     "getTime", {}),
    # Volume
    (r"wie laut ist (?:es|die lautstärke)|lautstärke (?:abfragen|anzeigen)|"
     r"volume (?:check|status)|how loud is it",
     "setVolume", {"action": "get"}),
    (r"(?:erhöhe|mach|setze|stelle|auf) (?:die )?(?:lautstärke|volume|sound) auf\s*(\d{1,3})\s*%",
     "setVolume", {"action": "set"}),
    (r"(?:erhöhe|mach|lauter|increase|louder).*(?:lautstärke|volume|sound)|"
     r"lauter|make it louder|turn it up",
     "setVolume", {"action": "up"}),
    (r"(?:verringere|mach|leiser|decrease|quieter|turn it down).*(?:lautstärke|volume|sound)|"
     r"leiser|make it quieter|turn it down",
     "setVolume", {"action": "down"}),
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
    match = re.search(r"(\d{1,3})\s*%", text)
    if not match:
        return None
    try:
        return max(0, min(100, int(match.group(1))))
    except ValueError:
        return None


def route_deterministic(text: str, cfg: Any = None) -> Optional[DeterministicRoute]:
    """Return a deterministic route for *text*, or ``None``.

    ``cfg`` is accepted for future context but not required; the route is
    intentionally independent of model configuration so it can never load a
    model.
    """
    normalised = _normalise(text)
    if not normalised:
        return None

    # Identity/capability questions are answered locally, without a tool.
    if re.search(
        r"(?:wie ist (?:dein|dir|euer) name|wer bist du|wie heißt du|"
        r"who (?:are|is) you|what(?:'s| is) your name|your name|"
        r"was kannst du|what can you do|was kann|what can)",
        normalised,
    ):
        english = bool(re.search(
            r"\b(who|what|you|your|can|do|does|is|are)\b", normalised
        )) and not re.search(r"(?:ich|mir|mein|meine|wie|wer|heißt|kannst)", normalised)
        if re.search(r"(?:kann|können|was kann|what can|capabilities|was kannst du)", normalised):
            reply = _IDENTITY_REPLIES["capabilities"]
        else:
            reply = _IDENTITY_REPLIES["name"]
        return DeterministicRoute(tool=None, args={}, reply=reply[1] if english else reply[0])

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

    # Weather is not in the main rule tuple (it needs the extracted location).
    if re.search(r"\bwetter\b|weather", normalised):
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
