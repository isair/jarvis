"""German number-word arithmetic and ambiguous-input clarification."""

import pytest

from jarvis.listening.intent_router import (
    arithmetic_clarification,
    arithmetic_reply,
)
from jarvis.reply import engine


@pytest.mark.parametrize("text,expected", [
    ("zwei mal drei", "2 * 3 ist 6."),
    ("zehn plus fünf", "10 + 5 ist 15."),
    ("hundert minus zwanzig", "100 - 20 ist 80."),
    ("rechne zwei mal zwei", "2 * 2 ist 4."),
    ("was ist drei plus vier", "3 + 4 ist 7."),
    ("wie viel ist drei plus vier", "3 + 4 ist 7."),
    ("einundzwanzig plus eine", "21 + 1 ist 22."),
])
def test_german_arithmetic_is_deterministic(text, expected):
    assert arithmetic_reply(text) == expected


@pytest.mark.parametrize("text", [
    "praxis mal mahnt zwei",
    "ich habe zwei Äpfel",
    "mach mal zwei bitte",
    "was ist die Hauptstadt von Frankreich?",
])
def test_german_arithmetic_rejects_non_expressions(text):
    # "mach mal zwei" is deliberately ambiguous; it must not execute math.
    assert arithmetic_reply(text) is None


def test_ambiguous_arithmetic_asks_for_intent():
    assert arithmetic_clarification("praxis mal mahnt zwei") is not None
    assert arithmetic_clarification("mach mal zwei") is not None
    assert arithmetic_clarification("ich habe zwei Äpfel") is None
    assert arithmetic_clarification("zwei mal drei") is None


def test_engine_clarifies_instead_of_guessing(monkeypatch, mock_config):
    def forbidden(**kwargs):
        raise AssertionError("LLM must not run for ambiguous arithmetic")

    monkeypatch.setattr(engine, "chat_with_messages", forbidden)

    def forbidden_tool(**kwargs):
        raise AssertionError("tool must not run")

    monkeypatch.setattr("jarvis.tools.registry.run_tool_with_retries", forbidden_tool)
    reply = engine.run_reply_engine(
        db=None,
        cfg=mock_config,
        tts=None,
        text="praxis mal mahnt zwei",
        dialogue_memory=None,
        language="de",
        quiet=True,
    )
    assert reply is not None
    assert "Rechnung" in reply