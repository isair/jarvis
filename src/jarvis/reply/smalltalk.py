"""Deterministic recognition of pure social turns.

Greetings, thanks, health questions and capability questions must not spend a
router call, a planner call or a memory/tool round trip.  Matching is intentionally
conservative: only complete utterances are treated as small talk, so a greeting
followed by a real request (``"Hallo, wie ist das Wetter?"``) still reaches the
normal routing path.
"""

from __future__ import annotations

import re

_GREETINGS = frozenset({
    "hallo", "hi", "hey", "yo", "howdy",
    "guten morgen", "guten tag", "guten abend", "guten nacht",
    "moin", "servus", "gruess dich", "gruess gott",
    "good morning", "good afternoon", "good evening", "good night",
    "hi there", "hey there",
    # Common non-English greetings keep the existing no-tool behaviour.
    "ni hao", "bonjour", "hola", "merhaba", "ciao", "salut", "ola",
})

_SMALLTALK = frozenset({
    # Thanks and closings only. Conversational questions (health, identity,
    # capability) are routed to Qwen for a real AI reply.
    "danke", "danke schoen", "vielen dank", "danke viel", "merci",
    "thanks", "thank you", "thank you very much",
    "bis spaeter", "goodbye", "bye", "tschuss", "tschuess",
    "auf wiedersehen", "good night",
})

# Folds German umlauts so typing "gruess" or "grüß" matches the same entry.
_UMLAUTS = str.maketrans({
    "ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss",
    "Ä": "ae", "Ö": "oe", "Ü": "ue", "ẞ": "ss",
})

_PUNCT = re.compile(r"[^\w\s']", re.UNICODE)
_WHITESPACE = re.compile(r"\s+")


def _normalise(text: str) -> str:
    """Lowercase, fold umlauts, keep apostrophes and collapse whitespace."""
    if not isinstance(text, str):
        return ""
    value = text.translate(_UMLAUTS).lower().strip()
    value = _PUNCT.sub(" ", value)
    value = _WHITESPACE.sub(" ", value).strip()
    # Whisper and users write "geht's" with an apostrophe; "geht es" is the
    # same question. Keep both forms in the table instead of rewriting tokens.
    return value


def _is_smalltalk_phrase(phrase: str) -> bool:
    if not phrase:
        return False
    if phrase in _GREETINGS or phrase in _SMALLTALK:
        return True
    for greeting in _GREETINGS:
        prefix = greeting + " "
        if phrase.startswith(prefix):
            rest = phrase[len(prefix):].strip()
            if rest in _SMALLTALK or rest in _GREETINGS:
                return True
    return False


_GREETING_LINES = {
    "guten morgen": "Guten Morgen! Schön, dich zu sehen.",
    "guten tag": "Guten Tag! Schön, dich zu sehen.",
    "guten abend": "Guten Abend! Schön, dich zu sehen.",
    "guten nacht": "Guten Nacht! Schöne Nacht.",
    "hallo": "Hallo! Schön, dich zu hören. Wie kann ich dir helfen?",
    "hi": "Hallo! Schön, dich zu hören. Wie kann ich dir helfen?",
    "hey": "Hallo! Schön, dich zu hören. Wie kann ich dir helfen?",
    "yo": "Hallo! Schön, dich zu hören. Wie kann ich dir helfen?",
    "howdy": "Hallo! Schön, dich zu hören. Wie kann ich dir helfen?",
    "moin": "Moin!",
    "servus": "Servus!",
    "gruess dich": "Grüß dich!",
    "good morning": "Guten Morgen!",
    "good afternoon": "Guten Tag!",
    "good evening": "Guten Abend!",
    "good night": "Guten Nacht!",
}

_HOW_ARE_YOU = frozenset({
    "wie geht es dir", "wie geht dir", "wie gehts dir", "wie gehts",
    "wie geht's dir", "wie geht's", "wie gehst du", "wie laeuft's", "wie laeuft es",
    "wie geht es ihnen", "how are you", "how do you do",
    "how is it going", "how are things",
})

_PLEASANT = frozenset({
    "schoen dich zu hoeren", "freut mich", "mir auch", "ganz gleichzeitig",
})

_THANKS = frozenset({
    "danke", "danke schoen", "vielen dank", "danke viel", "merci",
    "thanks", "thank you", "thank you very much",
})

_ACTIVITY = frozenset({
    "was machst du gerade", "was tust du gerade", "was machst du",
    "what are you doing", "what do you do",
})

_IDENTITY = frozenset({
    "wer bist du", "who are you", "wie heisst du", "what is your name",
})

_CAPABILITY = frozenset({
    "was kannst du", "what can you do",
})

_GOODBYE = frozenset({
    "bis spaeter", "goodbye", "bye", "tschuss", "tschuess",
    "auf wiedersehen", "good night",
})


def _core_reply(phrase: str, assistant_name: str) -> str | None:
    if phrase in _THANKS:
        return "Gerne! Wenn du noch etwas brauchst, sag einfach Bescheid."
    if phrase in _GOODBYE:
        return "Auf Wiedersehen! Bis bald."
    return None


def smalltalk_reply(text: str, assistant_name: str = "Jarvis") -> str | None:
    """Return a deterministic reply for closings and thanks, else None.

    Phase 62.1: greetings are no longer answered here — they go to Qwen for a
    natural, varied answer. Only closings and acknowledgements stay canned so
    the user gets an immediate short reply without an LLM call.
    """
    phrase = _normalise(text)
    if not phrase:
        return None
    name = (assistant_name or "Jarvis").strip() or "Jarvis"

    # Repeated phrase normalization (e.g. "tschüss tschüss")
    words = phrase.split()
    if len(words) >= 2 and len(words) % 2 == 0:
        middle = len(words) // 2
        if words[:middle] == words[middle:]:
            phrase = " ".join(words[:middle])

    return _core_reply(phrase, name)


def is_smalltalk(text: str) -> bool:
    """Return True only for deterministic closings and thanks.

    Phase 62.1: greetings ("hallo", "hi", "guten morgen", ...) must reach
    Qwen for a natural, varied answer — no canned greeting lines. Only
    closings and acknowledgements remain deterministic so the user gets an
    immediate "Auf Wiedersehen" without burning an LLM call.
    """
    phrase = _normalise(text)
    if not phrase:
        return False
    # Repeated phrase normalization (e.g. "tschüss tschüss")
    words = phrase.split()
    if len(words) >= 2 and len(words) % 2 == 0:
        middle = len(words) // 2
        if words[:middle] == words[middle:]:
            phrase = " ".join(words[:middle])
    return phrase in _SMALLTALK