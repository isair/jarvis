"""Tool routing runs on the fast tier.

The reply engine and the listener warmup path both need to pick the model
used for LLM-based tool selection, and they MUST pick the same one — if they
diverge, warmup loads the wrong model and the first real routing call eats a
cold-start stall. Both resolve through the single tier helper
(``resolve_model(cfg, Tier.FAST)``), which these tests exercise directly.

The key property: routing rides the small, fast, already-warm model
(``fast_model``), and only falls back to the chat model when no fast model
is set on a hand-built cfg — config load always resolves ``fast_model``.
"""

import pytest

from jarvis.llm import resolve_model, Tier


class _Cfg:
    """Minimal cfg stand-in with only the attributes the resolver reads."""

    def __init__(self, fast="", chat=""):
        self.fast_model = fast
        self.llm_chat_model = chat


class TestSingleChatModelResolution:
    """All LLM contexts use the single chat model; there is no fast tier."""

    def test_fast_tier_returns_the_chat_model(self):
        cfg = _Cfg(fast="judge-m", chat="chat-m")
        assert resolve_model(cfg, Tier.FAST) == "chat-m"

    def test_falls_through_to_chat_when_fast_unset(self):
        cfg = _Cfg(fast="", chat="chat-m")
        assert resolve_model(cfg, Tier.FAST) == "chat-m"

    def test_returns_empty_when_nothing_configured(self):
        cfg = _Cfg(fast="", chat="")
        assert resolve_model(cfg, Tier.FAST) == ""

    def test_robust_to_missing_attributes(self):
        class Partial:
            llm_chat_model = "only-chat"
        assert resolve_model(Partial(), Tier.FAST) == "only-chat"

    def test_warmup_and_engine_pick_the_same_model(self):
        cfg = _Cfg(fast="small-m", chat="big-m")
        assert resolve_model(cfg, Tier.FAST) == resolve_model(cfg, Tier.CHAT) == "big-m"
