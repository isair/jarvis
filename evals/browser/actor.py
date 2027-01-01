"""Each browser trial runs its named model on the selected loopback port."""

import os
from unittest.mock import patch

from evals.helpers import MockConfig


def actor_config(model, port, *, search=False):
    base = f"http://127.0.0.1:{port}"
    with patch.dict(
        os.environ, EVAL_JUDGE_BASE_URL="", EVAL_JUDGE_MODEL="", EVAL_JUDGE_PROVIDER=""
    ):
        return MockConfig(
            ollama_base_url=base,
            llm_provider="ollama",
            llm_base_url=base,
            llm_chat_model=model,
            ollama_chat_model=model,
            fast_model=model,
            location_enabled=False,
            web_search_enabled=search,
            voice_debug=False,
        )
