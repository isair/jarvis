"""Transcript quality heuristics and clarification before tool execution."""

import pytest

from jarvis.listening.intent_router import transcript_is_unreliable
from jarvis.reply import engine


@pytest.mark.parametrize("text,expected", [
    ("", True),
    ("   ", True),
    ("äh äh", True),
    ("!!! ???", True),
    ("buh buh buh", True),
    ("praxis mal mahnt zwei", False),
    ("Wie viel RAM ist frei?", False),
    ("ja", False),
    ("Mach das Licht an", False),
])
def test_transcript_quality_is_conservative(text, expected):
    assert transcript_is_unreliable(text) is expected


def test_engine_clarifies_filler_without_llm(monkeypatch, mock_config):
    def forbidden(**kwargs):
        raise AssertionError("LLM must not run for unreliable transcript")

    def forbidden_tool(**kwargs):
        raise AssertionError("tool must not run for unreliable transcript")

    monkeypatch.setattr(engine, "chat_with_messages", forbidden)
    monkeypatch.setattr("jarvis.tools.registry.run_tool_with_retries", forbidden_tool)
    reply = engine.run_reply_engine(
        db=None,
        cfg=mock_config,
        tts=None,
        text="äh äh",
        dialogue_memory=None,
        language="de",
        quiet=True,
    )
    assert reply is not None
    assert "verstanden" in reply or "präzisieren" in reply