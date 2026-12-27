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
    # Health / state questions. Normalisation folds umlauts, so the
    # folded forms ("laeuft", "schoen") match the spoken variants.
    "wie geht es dir", "wie geht dir", "wie gehts dir", "wie gehts",
    "wie geht's dir", "wie geht's", "wie gehst du", "wie laeuft's", "wie laeuft es",
    "wie geht es ihnen", "how are you", "how do you do",
    "how is it going", "how are things", "how is everything",
    "wie war dein tag", "how was your day",
    # Pleasantries / conversational openers.
    "schoen dich zu hoeren", "freut mich", "mir auch",
    # Activity / identity questions.
    "was machst du gerade", "was tust du gerade", "was machst du",
    "what are you doing", "what do you do",
    "wer bist du", "who are you", "wie heisst du", "what is your name",
    "what can you do", "was kannst du",
    # Thanks and closings.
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
    if phrase in _HOW_ARE_YOU:
        return "Danke der Nachfrage — mir geht es gut. Und dir?"
    if phrase in _THANKS:
        return "Gerne! Wenn du noch etwas brauchst, sag einfach Bescheid."
    if phrase in _ACTIVITY:
        return "Ich warte auf deine nächste Anfrage und bin bereit zu helfen."
    if phrase in _PLEASANT:
        return "Ganz gleichzeitig! Schön, dich zu hören."
    if phrase in _IDENTITY:
        return f"Ich bin {assistant_name}, dein Assistent. Wie kann ich dir helfen?"
    if phrase in _CAPABILITY:
        return "Ich kann dir bei Fragen, Wetter, Uhrzeit, Suchen und Erinnern helfen."
    if phrase in _GOODBYE:
        return "Auf Wiedersehen! Bis bald."
    return None


def smalltalk_reply(text: str, assistant_name: str = "Jarvis") -> str | None:
    """Return a natural German reply for common social turns, else None.

    This is a deliberate small template layer for the local 0.5B model: the
    most frequent greetings/thanks/health questions are short enough that a
    stable German reply is better than a plausible but awkward generation.
    Anything not listed falls through to the normal reply-only LLM path.
    """
    phrase = _normalise(text)
    if not phrase:
        return None
    name = (assistant_name or "Jarvis").strip() or "Jarvis"

    # Repeated greeting/full phrase ("Hallo! Hallo!").
    words = phrase.split()
    if len(words) >= 2 and len(words) % 2 == 0:
        middle = len(words) // 2
        if words[:middle] == words[middle:]:
            phrase = " ".join(words[:middle])

    # Greeting optionally followed by another social turn.
    for greeting in sorted(_GREETINGS, key=len, reverse=True):
        if phrase == greeting:
            return _GREETING_LINES.get(
                greeting, "Hallo! Schön, dich zu hören. Wie kann ich dir helfen?"
            )
        prefix = greeting + " "
        if phrase.startswith(prefix):
            rest = phrase[len(prefix):]
            if rest in _SMALLTALK or rest in _GREETINGS:
                line = _GREETING_LINES.get(greeting, "Hallo!")
                if rest in _HOW_ARE_YOU:
                    return f"{line} Danke der Nachfrage — mir geht es gut. Und dir?"
                if rest in _THANKS:
                    return f"{line} Gerne! Wenn du noch etwas brauchst, sag einfach Bescheid."
                if rest in _ACTIVITY:
                    return f"{line} Ich warte auf deine nächste Anfrage und bin bereit zu helfen."
                if rest in _PLEASANT:
                    return f"{line} Ganz gleichzeitig! Schön, dich zu hören."
                if rest in _IDENTITY:
                    return f"{line} Ich bin {name}, dein Assistent. Wie kann ich dir helfen?"
                if rest in _CAPABILITY:
                    return f"{line} Ich kann dir bei Fragen, Wetter, Uhrzeit, Suchen und Erinnern helfen."
                if rest in _GOODBYE:
                    return f"{line} Auf Wiedersehen! Bis bald."

    return _core_reply(phrase, name)


def is_smalltalk(text: str) -> bool:
    """Return True when *text* is a complete social turn with no task intent."""
    phrase = _normalise(text)
    if not phrase:
        return False
    if _is_smalltalk_phrase(phrase):
        return True

    # Repeated greetings, including a repeated full phrase ("Hallo! Hallo!")
    # and a repeated question ("Hallo wie geht's dir. Hallo wie geht's dir?").
    words = phrase.split()
    if len(words) >= 2 and len(words) % 2 == 0:
        middle = len(words) // 2
        if words[:middle] == words[middle:]:
            return _is_smalltalk_phrase(" ".join(words[:middle]))
    if len(words) >= 2 and len(set(words)) == 1 and words[0] in _GREETINGS:
        return True
    return False