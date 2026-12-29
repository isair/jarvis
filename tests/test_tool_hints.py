"""Deterministic weather/time/web-search hints and their guard rails."""

import pytest

from jarvis.reply.tool_hints import suggest_tool, suggest_web_search

TOOLS = {"getWeather", "getTime", "webSearch", "timer"}


@pytest.mark.parametrize(
    "query,tool,place",
    [
        ("Wie ist das Wetter?", "getWeather", None),
        ("Wie ist das Wetter in Berlin?", "getWeather", "Berlin"),
        ("What's the weather in Tokyo?", "getWeather", "Tokyo"),
        ("Was ist die Zeit?", "getTime", None),
        ("Was ist die Zeit in Berlin?", "getTime", "Berlin"),
        ("Wie spät ist es in Wien?", "getTime", "Wien"),
    ],
)
def test_weather_time_hints(query, tool, place):
    hint = suggest_tool(query, TOOLS)
    assert hint is not None
    assert hint.name == tool
    if place is None:
        assert "<location>" not in hint.step
        assert "location=" not in hint.step
    else:
        assert place in hint.step
        assert "<location>" not in hint.step


def test_weather_hint_needs_place_only_when_named():
    # No place: the tool may auto-detect or ask; do not invent a placeholder.
    assert suggest_tool("Wie ist das Wetter heute?", TOOLS).step == "getWeather"
    # Named place: concrete argument, no resolver/LLM call needed.
    assert "Berlin" in suggest_tool("Wie ist das Wetter in Berlin?", TOOLS).step


def test_multi_intent_does_not_use_hint():
    assert suggest_tool("Wie ist das Wetter und was ist die Zeit?", TOOLS) is None
    assert suggest_tool("Suche das Wetter und rufe einen Timer", TOOLS) is None


def test_long_query_does_not_use_hint():
    query = "Wie ist das Wetter in Berlin und was ist die Zeit dort und welcher Plan steht an"
    assert len(query.split()) > 12
    assert suggest_tool(query, TOOLS) is None


def test_unavailable_tool_does_not_use_hint():
    assert suggest_tool("Wie ist das Wetter?", {"webSearch"}) is None


def test_web_search_hint_distils_verbose_query():
    hint = suggest_web_search("Suche Python Tutorials", TOOLS)
    assert hint is not None
    assert hint.name == "webSearch"
    assert hint.step == "webSearch search_query='Python Tutorials'"


def test_web_search_hint_ignores_local_or_memory_intent():
    assert suggest_web_search("Suche in meinen Dateien nach Python", TOOLS) is None
    assert suggest_web_search("Was habe ich gestern gegessen", TOOLS) is None


def test_web_search_not_used_for_weather_or_time():
    assert suggest_web_search("Wie ist das Wetter in Berlin?", TOOLS) is None
    assert suggest_web_search("Was ist die Zeit?", TOOLS) is None


def test_web_search_requires_tool_available():
    assert suggest_web_search("Suche Python Tutorials", {"getWeather"}) is None