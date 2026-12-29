"""Phase 67: natural conversation, contextual one-word replies, memory
privacy, and deterministic volume routing.

These tests use the real deterministic router/keyword selector where
possible and a mocked chat model for prompt assertions.  No real actions
are executed: the volume tests only inspect the route/arguments.
"""

import pytest

from jarvis.config import load_settings
from jarvis.listening.intent_router import is_incomplete_input, route_deterministic
from jarvis.memory.graph_ops import format_warm_directives_block, format_warm_profile_block
from jarvis.reply import engine
from jarvis.tools.builtin.system_tools import SetVolumeTool
from jarvis.tools.registry import available_builtin_tools
from jarvis.tools.selection import _select_keyword, _tokenise

pytestmark = pytest.mark.unit


def test_tokenise_folds_umlauts():
    assert _tokenise("Lautstärke") == ["lautstaerke"]
    assert _tokenise("künstliche") == ["kuenstliche"]


def test_keyword_selection_finds_volume_with_umlauts():
    cfg = load_settings()
    tools = available_builtin_tools(cfg)
    selected = _select_keyword(
        "dann augenhöhe mal die lautstärke auf maximum", tools, {}
    )
    assert "setVolume" in selected


@pytest.mark.parametrize("text,action,percent", [
    ("Stell die Lautstärke auf Maximum", "set", 100),
    ("Stell die Lautstärke auf 50 Prozent", "set", 50),
    ("Schalte den Ton stumm", "set", 0),
    ("Mach den Ton leiser", "down", None),
    ("Mach die Lautstärke lauter", "up", None),
    ("Wie laut ist es?", "get", None),
])
def test_deterministic_volume_routing(text, action, percent):
    route = route_deterministic(text)
    assert route is not None
    assert route.tool == "setVolume"
    assert route.args["action"] == action
    if percent is not None:
        assert route.args["percent"] == percent


@pytest.mark.parametrize("text", [
    "also", "warum", "was denn", "wie denn", "ja", "nein", "okay",
])
def test_contextual_one_words_are_not_incomplete(text):
    assert is_incomplete_input(text) is False


def test_unknown_single_word_is_incomplete():
    assert is_incomplete_input("blorb") is True


def test_warm_profile_formatter_omits_user_facts_by_default():
    profile = {
        "user": "The user confirmed their test project 'Orion'",
        "directives": "Always answer in German.",
    }
    block = format_warm_directives_block(profile)
    assert "Orion" not in block
    assert "Always answer in German." in block
    # The combined formatter remains available for callers that explicitly
    # want both sections.
    assert "Orion" in format_warm_profile_block(profile)


def test_volume_tool_accepts_maximum_and_prozent_strings():
    assert SetVolumeTool._coerce_percent("maximum") == 100
    assert SetVolumeTool._coerce_percent("50 Prozent") == 50
    assert SetVolumeTool._coerce_percent("stumm") == 0


def test_engine_prompt_excludes_warm_profile_user_facts(
    monkeypatch, mock_config, db, dialogue_memory
):
    mock_config.llm_chat_model = "gpt-oss:20b"
    mock_config.tool_selection_strategy = "keyword"
    mock_config.memory_digest_enabled = False
    mock_config.tool_result_digest_enabled = False
    mock_config.memory_enrichment_source = "diary"
    monkeypatch.setattr(engine, "plan_query", lambda **kwargs: ["Reply to the user."])
    monkeypatch.setattr(engine, "select_tools", lambda **kwargs: ["stop"])
    class _FakeGraphConnection:
        def execute(self, *args, **kwargs):
            return None

    class _FakeGraphStore:
        def __init__(self, *args, **kwargs):
            self.conn = _FakeGraphConnection()

        def get_warm_profile_revision(self):
            return 1

        def close(self):
            pass

    monkeypatch.setattr("jarvis.memory.graph.GraphMemoryStore", _FakeGraphStore)
    monkeypatch.setattr(
        "jarvis.memory.graph_ops.build_warm_profile",
        lambda store: {
            "user": "The user confirmed their test project 'Orion'",
            "directives": "Always answer in German.",
        },
    )

    captured = {}

    def chat(cfg, messages, **kwargs):
        captured["system"] = "\n".join(
            message.get("content", "")
            for message in messages
            if message.get("role") == "system"
        )
        return {"message": {"content": "Antwort"}}

    monkeypatch.setattr(engine, "chat_with_messages", chat)
    dialogue_memory.clear_hot_cache()

    reply = engine.run_reply_engine(
        db,
        mock_config,
        None,
        "Erkläre kurz die Quantenmechanik",
        dialogue_memory,
        quiet=True,
        spoken_output=False,
    )

    assert reply == "Antwort"
    assert "Orion" not in captured["system"]
    assert "Always answer in German." in captured["system"]