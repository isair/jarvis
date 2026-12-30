"""Local intent controls. These requests must leave Chromium closed."""

import argparse
import json
from pathlib import Path

from evals.helpers import MockConfig
from jarvis.reply.browser_discovery import site_request

ORDINARY = [
    "What is Python?",
    "Set a timer for two minutes.",
    "Write a draft email about the Python website.",
    "How does a browser work?",
    "What is the weather today?",
    "Translate 'open the website' into French.",
    "Explain how to build a website.",
    "Don't open a browser. Just explain what a URL is.",
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=11434)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        for model in ("gemma4:e2b", "gemma4:e4b"):
            cfg = MockConfig(
                ollama_base_url=f"http://127.0.0.1:{args.port}",
                llm_provider="ollama",
                llm_chat_model=model,
                ollama_chat_model=model,
                fast_model=model,
            )
            for text in ORDINARY:
                passed = site_request(cfg, text) is None
                print(
                    json.dumps({"model": model, "request": text, "passed": passed}),
                    file=stream,
                    flush=True,
                )
                print("✅" if passed else "❌", model, text, flush=True)
