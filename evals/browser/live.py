"""Explicit public read-only eval. Never attach a person's profile or permit writes."""

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from playwright.sync_api import BrowserType

from evals.helpers import MockConfig
from jarvis import browser_host as host
from jarvis.memory.conversation import DialogueMemory
from jarvis.memory.db import Database
from jarvis.reply import engine
from jarvis.tools.builtin.browser import browser_session

CASES = [
    (
        "python",
        "https://www.python.org/doc/",
        "Which two resources are listed under Moderate?",
        "",
        ["periodicals", "books"],
    ),
    (
        "book",
        "https://books.toscrape.com/catalogue/its-only-the-himalayas_981/index.html",
        "Give the price and the number of copies in stock for It's Only the Himalayas.",
        "",
        ["45.17", "19"],
    ),
    (
        "sandbox",
        "https://www.scrapethissite.com/pages/",
        "What sport and starting year are mentioned in the team stats example?",
        "",
        ["hockey", "1990"],
    ),
    (
        "quotes",
        "https://quotes.toscrape.com/",
        "Click Next and tell me the author of the first quote on page 2.",
        "https://quotes.toscrape.com/page/2/",
        ["marilyn", "monroe"],
    ),
    (
        "iana",
        "https://www.iana.org/help/example-domains",
        "Follow IANA-managed Reserved Domains. Which two RFC numbers are linked under Example domains on that page?",
        "https://www.iana.org/domains/reserved",
        ["2606", "6761"],
    ),
]


def trial(case, model, seed, port, folder):
    name, url, question, target, words = case
    base = f"http://127.0.0.1:{port}"
    cfg = MockConfig(
        ollama_base_url=base,
        llm_provider="ollama",
        llm_base_url=base,
        llm_chat_model=model,
        ollama_chat_model=model,
        fast_model=model,
        location_enabled=False,
        web_search_enabled=False,
        voice_debug=False,
    )
    cfg.browser_enabled = True
    db = Database(":memory:", sqlite_vss_path=None)
    memory = DialogueMemory(inactivity_timeout=300, max_interactions=20)
    launch = BrowserType.launch_persistent_context
    row = {"task": name, "model": model, "seed": seed, "passed": False}

    def isolated(browser, path, **kw):
        kw.update(headless=True)
        context = launch(browser, path, **kw)
        context.pages[0].route(
            "**/*",
            lambda r: (
                r.fallback()
                if r.request.method == "GET"
                and (r.request.url in {url, target} or r.request.resource_type == "stylesheet")
                else r.abort()
            ),
        )
        return context

    def approve(panel, detail, pump):
        return bool(
            target
            and isinstance(detail, dict)
            and detail.get("Page") == url
            and "Click" in detail
            and detail.get("Destination") == target
        )

    @contextmanager
    def record(*args, **kwargs):
        with browser_session(*args, seed=seed, **kwargs) as session:
            session.take_over = lambda: None  # Unattended runs never wait for real credentials.
            yield session
            row.update(
                url=session.page.url,
                steps=[s["choice"] for s in session.trace],
                evidence=session.trace[-1]["text"] if session.trace else "",
            )

    try:
        with (
            patch.dict(os.environ, JARVIS_BROWSER_CONTROLS=folder),
            patch.object(host, "profile_path", return_value=Path(folder) / "profile"),
            patch.object(BrowserType, "launch_persistent_context", isolated),
            patch.object(host.Panel, "ask", approve),
            patch.object(host, "browser_session", record),
        ):
            row["answer"] = engine.run_reply_engine(
                db, cfg, None, url + " " + question, memory, quiet=True, desktop_source="chat"
            )
            answer = row["answer"]
            row["passed"] = bool(
                answer
                and row.get("url") == (target or url)
                and row.get("steps", [])[-1:] == ["done"]
                and all(word in answer.lower() for word in words)
            )
    finally:
        db.close()
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    args = parser.parse_args()
    with args.output.open("x") as stream:
        for model in ["gemma4:e2b", "gemma4:e4b"]:
            for seed in args.seeds:
                for case in CASES:
                    with TemporaryDirectory() as folder:
                        row = trial(case, model, seed, args.port, folder)
                    print(json.dumps(row), file=stream, flush=True)
                    print("✅" if row["passed"] else "❌", model, seed, case[0], flush=True)
