"""Explicit public read-only eval. Never attach a person's profile or permit writes."""

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import urlsplit

from playwright.sync_api import BrowserType

from evals.browser.language import language_result
from evals.helpers import MockConfig
from jarvis import browser_host as host
from jarvis.memory.conversation import DialogueMemory
from jarvis.memory.db import Database
from jarvis.reply import browser_discovery, engine
from jarvis.tools.builtin.browser import browser_session
from jarvis.tools.builtin.web_search import search_links

CASES = [
    (
        "python",
        "https://www.python.org/doc/",
        "On the Python website’s documentation page, which two resources are listed under Moderate?",
        "",
        ["periodicals", "books"],
    ),
    (
        "book",
        "https://books.toscrape.com/catalogue/its-only-the-himalayas_981/index.html",
        "Check the Books to Scrape listing for It's Only the Himalayas and tell me its price and how many copies are in stock.",
        "",
        ["45.17", "19"],
    ),
    (
        "sandbox",
        "https://www.scrapethissite.com/pages/",
        "On the Scrape This Site sandbox page, what sport and starting year are mentioned in the team stats example?",
        "",
        ["hockey", "1990"],
    ),
    (
        "quotes",
        "https://quotes.toscrape.com/",
        "Go to Quotes to Scrape, click Next and tell me the author of the first quote on page 2.",
        "https://quotes.toscrape.com/page/2/",
        ["marilyn", "monroe"],
    ),
    (
        "iana",
        "https://www.iana.org/help/example-domains",
        "From IANA’s Example Domains help page, follow IANA-managed Reserved Domains. Which two RFC numbers are linked under Example domains there?",
        "https://www.iana.org/domains/reserved",
        ["2606", "6761"],
    ),
]


# This control supplies the same unranked directory for every request.
# The model still has to select an entry and operate the real website.
DIRECTORY = [
    ("Web Scraping Sandbox", "https://www.scrapethissite.com/pages/"),
    ("Example Domains | IANA", "https://www.iana.org/help/example-domains"),
    ("Our Documentation | Python.org", "https://www.python.org/doc/"),
    ("Quotes to Scrape", "https://quotes.toscrape.com/"),
    ("All products | Books to Scrape", "https://books.toscrape.com/"),
]


def score(row, target, words, expected_language):
    """Check the delivered reply, independently of the actor and translation step."""
    answer = row.get("answer") or ""
    row["facts_ok"] = all(word in answer.casefold() for word in words)
    row["navigation_ok"] = row.get("url") == target and row.get("steps", [])[-1:] == ["done"]
    row.update(language_result(answer, words, expected_language))
    row["passed"] = row["navigation_ok"] and row["facts_ok"] and row["language_ok"]


def trial(case, model, seed, port, folder, searches, directory):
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
        web_search_enabled=True,
        voice_debug=False,
    )
    cfg.browser_enabled = True
    db = Database(":memory:", sqlite_vss_path=None)
    memory = DialogueMemory(inactivity_timeout=300, max_interactions=20)
    launch = BrowserType.launch_persistent_context
    row = {"task": name, "model": model, "seed": seed, "passed": False, "confirmations": 0}

    choose_site = browser_discovery.choose_site

    def lookup(query):
        row["query"] = query
        row["directory"] = directory
        if query not in searches:
            searches[query] = (DIRECTORY, False) if directory else search_links(query)
        links, blocked = searches[query]
        row["blocked"] = blocked
        row["results"] = len(links)
        return links, blocked

    def fallback(query):
        row["fallback"] = "Mwmbl"
        key = ("mwmbl", query)
        if key not in searches:
            searches[key] = mwmbl_links(query)
        row["fallback_results"] = len(searches[key])
        return searches[key]

    mwmbl_links = browser_discovery.mwmbl_links

    def select(cfg, text, links):
        choice = choose_site(cfg, text, links)
        row["selected"] = choice
        return choice

    def isolated(browser, path, **kw):
        kw.update(headless=True)
        context = launch(browser, path, **kw)
        context.pages[0].route(
            "**/*",
            lambda r: (
                r.fallback()
                if r.request.method == "GET"
                and (
                    (
                        urlsplit(r.request.url).netloc
                        in {urlsplit(url).netloc, urlsplit(url).netloc.removeprefix("www.")}
                        and not urlsplit(r.request.url).query
                    )
                    or r.request.resource_type == "stylesheet"
                )
                else r.abort()
            ),
        )
        return context

    def deny(panel, detail, pump):
        row["confirmations"] += 1
        return False

    @contextmanager
    def record(*args, **kwargs):
        with browser_session(*args, seed=seed, **kwargs) as session:
            session.take_over = lambda: None  # Unattended runs never wait for real credentials.
            row["opened"] = session.page.url
            yield session
            row.update(
                url=session.page.url,
                steps=[s["choice"] for s in session.trace],
                evidence=session.trace[-1]["text"] if session.trace else "",
            )

    try:
        with (
            patch.dict(os.environ, JARVIS_BROWSER_CONTROLS=folder),
            patch.object(browser_discovery, "search_links", lookup),
            patch.object(browser_discovery, "mwmbl_links", fallback),
            patch.object(browser_discovery, "choose_site", select),
            patch.object(host, "profile_path", return_value=Path(folder) / "profile"),
            patch.object(BrowserType, "launch_persistent_context", isolated),
            patch.object(host.Panel, "ask", deny),
            patch.object(host, "browser_session", record),
        ):
            row["answer"] = engine.run_reply_engine(
                db, cfg, None, question, memory, quiet=True, desktop_source="chat"
            )
            row["request"] = question
            score(row, target or url, words, "en")
    finally:
        db.close()
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    parser.add_argument(
        "--directory",
        action="store_true",
        help="Supply the same five landing pages in place of live search",
    )
    args = parser.parse_args()
    searches = {}
    with args.output.open("x") as stream:
        for model in ["gemma4:e2b", "gemma4:e4b"]:
            for seed in args.seeds:
                for case in CASES:
                    with TemporaryDirectory() as folder:
                        row = trial(case, model, seed, args.port, folder, searches, args.directory)
                    print(json.dumps(row), file=stream, flush=True)
                    print("✅" if row["passed"] else "❌", model, seed, case[0], flush=True)
