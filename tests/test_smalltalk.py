"""Deterministic small-talk recognition (Phase 62.1).

Phase 62.1: greetings, health questions and general small talk now reach
Qwen3-0.6B so the answer is natural and varied. Only closings and thanks
remain deterministic so the user gets an immediate short reply without an
LLM call.
"""

import pytest

from jarvis.reply.smalltalk import is_smalltalk, smalltalk_reply


# Only closings and thanks stay deterministic.
SMALLTALK = [
    "Danke!",
    "Danke schön",
    "Vielen Dank!",
    "Thank you",
    "Tschüss!",
    "Auf Wiedersehen",
    "Goodbye",
]

# Greetings and conversational questions are NOT intercepted — they go to Qwen.
GREETINGS_GO_TO_LLM = [
    "Hallo!",
    "Hey!",
    "Guten Morgen!",
    "Guten Tag!",
    "Guten Abend!",
    "Moin!",
    "Servus!",
    "Grüß Gott",
    "Hi there",
    "Good morning",
    "Wie geht es dir?",
    "Wie geht's dir?",
    "Wie geht es dir",
    "Was machst du gerade?",
    "Wer bist du?",
    "Wie heißt du?",
    "Was kannst du?",
    "Wie war dein Tag?",
]

NOT_SMALLTALK = [
    "Hallo, wie ist das Wetter?",
    "Hallo, ich brauche ein Wetter",
    "Was ist die Zeit?",
    "Wie ist das Wetter in Berlin?",
    "Suche Python Tutorials",
    "Danke, jetzt ruf mich an",
    "Was machst du gerade, wie ist das Wetter?",
    "Hallo, ich habe eine Frage",
    "Erzähl mir einen Witz",
    "Öffne die Fenster",
]


@pytest.mark.parametrize("text", SMALLTALK)
def test_is_smalltalk_true_for_closings_and_thanks(text):
    assert is_smalltalk(text)


@pytest.mark.parametrize("text", GREETINGS_GO_TO_LLM)
def test_greetings_and_questions_go_to_llm(text):
    # Phase 62.1: greetings are NOT intercepted by smalltalk.
    assert not is_smalltalk(text)


@pytest.mark.parametrize("text", NOT_SMALLTALK)
def test_is_smalltalk_false_for_tasks_or_mixed_utterances(text):
    assert not is_smalltalk(text)


@pytest.mark.parametrize(
    "text,fragment",
    [
        ("Danke!", "Gerne"),
        ("Tschüss!", "Auf Wiedersehen"),
    ],
)
def test_canned_reply_for_closings(text, fragment):
    reply = smalltalk_reply(text)
    assert reply is not None
    assert fragment in reply
    lowered = reply.lower()
    assert "tool" not in lowered
    assert "plan" not in lowered


@pytest.mark.parametrize("text", GREETINGS_GO_TO_LLM)
def test_no_canned_reply_for_greetings(text):
    # Greetings must not be answered from templates — Qwen handles them.
    assert smalltalk_reply(text) is None


def test_no_canned_reply_for_task_queries():
    assert smalltalk_reply("Hallo, wie ist das Wetter?") is None
    assert smalltalk_reply("Suche Python Tutorials") is None


def test_repeated_closing_normalized():
    reply = smalltalk_reply("Tschüss! Tschüss!")
    assert reply is not None
    assert reply.count("Auf Wiedersehen") == 1
