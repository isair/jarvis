"""The setup capability probe elicits a native tool call from a local model."""

import pytest

from evals.conftest import requires_judge_llm
from evals.helpers import voice_config
from jarvis.llm import OpenAICompatibleBackend

pytestmark = [pytest.mark.eval, requires_judge_llm]


def test_setup_probe_observes_a_native_noop_call(record_property):
    settings = voice_config()
    base_url = settings.llm_base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url += "/v1"
    observed = []

    class ObservedBackend(OpenAICompatibleBackend):
        def chat(self, *args, **kwargs):
            response = super().chat(*args, **kwargs)
            if kwargs.get("tools"):
                offered = kwargs["tools"][0]["function"]["name"]
                message = (response or {}).get("message", {})
                calls = message.get("tool_calls") or []
                observed.append((offered, [call.get("function") for call in calls]))
            return response

    result = ObservedBackend(base_url).check_capabilities(settings.llm_chat_model)
    record_property("model", settings.llm_chat_model)
    record_property("tool_observation", repr(observed))
    assert result.reachable and result.chat
    assert len(observed) == 1, observed
    offered, calls = observed[0]
    assert {"name": offered, "arguments": {}} in calls, observed
    assert result.tools
