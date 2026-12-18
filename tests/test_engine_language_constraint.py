"""Tests for the voice-language constraint in the reply engine system message.

The engine must only inject "Always respond in English" when the active TTS
voice is English. Piper ships voices for 40+ languages; applying the English
constraint when a non-English voice is configured prevents the assistant from
replying in the user's language.
"""

from unittest.mock import Mock, patch

import pytest

from src.jarvis.reply.engine import run_reply_engine
from src.jarvis.memory.conversation import DialogueMemory


def _mock_cfg(tts_engine: str = "piper", piper_model_path=None):
    cfg = Mock()
    cfg.ollama_base_url = "http://localhost:11434"
    cfg.ollama_chat_model = "test-large"
    cfg.llm_chat_model = "test-large"
    cfg.fast_model = "test-large"
    cfg.llm_provider = "ollama"
    cfg.llm_base_url = "http://localhost:11434"
    cfg.llm_api_key = ""
    cfg.voice_debug = False
    cfg.llm_tools_timeout_sec = 8.0
    cfg.llm_embed_timeout_sec = 10.0
    cfg.llm_chat_timeout_sec = 45.0
    cfg.llm_digest_timeout_sec = 8.0
    cfg.llm_embedding_timeout_sec = 10.0
    cfg.memory_enrichment_max_results = 5
    cfg.memory_enrichment_source = "diary"
    cfg.memory_digest_enabled = False
    cfg.tool_result_digest_enabled = False
    cfg.location_ip_address = None
    cfg.location_auto_detect = False
    cfg.location_enabled = False
    cfg.agentic_max_turns = 8
    cfg.tool_search_max_calls = 3
    cfg.tool_selection_strategy = "all"
    cfg.tool_carryover_max_turns = 2
    cfg.tool_carryover_per_entry_chars = 1200
    cfg.mcps = {}
    cfg.llm_thinking_enabled = False
    cfg.skills_enabled = False
    cfg.tts_engine = tts_engine
    cfg.tts_piper_model_path = piper_model_path
    cfg.ollama_embed_model = "test-embed"
    cfg.embedding_model = "test-embed"
    cfg.db_path = ":memory:"
    cfg.wake_word = "jarvis"
    return cfg


def _run_and_capture_system_message(**cfg_kwargs):
    """Run the engine once and return the system message content."""
    captured = {}

    def fake_chat(messages, **_kwargs):
        if not captured:
            captured["system"] = next(
                (m["content"] for m in messages if m.get("role") == "system"), ""
            )
        return {"message": {"content": "ok"}}

    with (
        patch("src.jarvis.reply.engine.chat_with_messages", side_effect=fake_chat),
        patch("src.jarvis.reply.engine.extract_text_from_response", return_value="ok"),
        patch("src.jarvis.reply.engine.select_tools", return_value=[]),
        patch("src.jarvis.reply.engine.plan_query", return_value=[]),
        patch("src.jarvis.reply.engine.extract_search_params_for_memory", return_value={}),
        patch("src.jarvis.memory.graph_ops.format_warm_profile_block", return_value=""),
        patch("src.jarvis.memory.graph_ops.build_warm_profile", return_value={"user": "", "directives": ""}),
        patch("src.jarvis.memory.graph.GraphMemoryStore"),
    ):
        run_reply_engine(
            db=Mock(),
            cfg=_mock_cfg(**cfg_kwargs),
            tts=None,
            text="hola",
            dialogue_memory=DialogueMemory(),
        )

    return captured.get("system", "")


ENGLISH_CONSTRAINT = "Always respond in English"


@pytest.mark.unit
class TestEnglishConstraintByVoice:
    def test_piper_no_path_adds_english_constraint(self):
        """Default piper (en_GB-alan-medium) must enforce English."""
        system_msg = _run_and_capture_system_message(
            tts_engine="piper", piper_model_path=None
        )
        assert ENGLISH_CONSTRAINT in system_msg

    def test_piper_explicit_english_voice_adds_constraint(self):
        """Explicitly configured English voice must enforce English."""
        system_msg = _run_and_capture_system_message(
            tts_engine="piper",
            piper_model_path="/models/piper/en_GB-alan-medium.onnx",
        )
        assert ENGLISH_CONSTRAINT in system_msg

    def test_piper_spanish_voice_no_english_constraint(self):
        """Non-English Piper voice must NOT enforce English."""
        system_msg = _run_and_capture_system_message(
            tts_engine="piper",
            piper_model_path="/models/piper/es_ES-davefx-medium.onnx",
        )
        assert ENGLISH_CONSTRAINT not in system_msg

    def test_piper_other_non_english_voice_no_constraint(self):
        """Any non-en_ Piper voice must not add the English constraint."""
        system_msg = _run_and_capture_system_message(
            tts_engine="piper",
            piper_model_path="C:/voices/de_DE-thorsten-medium.onnx",
        )
        assert ENGLISH_CONSTRAINT not in system_msg

    def test_chatterbox_adds_english_constraint(self):
        """Chatterbox is English-only regardless of any path setting."""
        system_msg = _run_and_capture_system_message(
            tts_engine="chatterbox", piper_model_path=None
        )
        assert ENGLISH_CONSTRAINT in system_msg
