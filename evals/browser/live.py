"""Explicit public read-only eval. Never attach a person's profile or permit writes."""

import argparse
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import urlsplit

from playwright.sync_api import BrowserType, Error

from evals.browser.actor import actor_config
from evals.browser.generalisation import (
    COMPACT_GOALS,
    GOALS,
    RESEARCH_GOALS,
    Goal,
    assess,
)
from evals.browser.language import language_result
from jarvis import browser_host as host
from jarvis.memory.conversation import DialogueMemory
from jarvis.memory.db import Database
from jarvis.reply import browser_discovery, engine
from jarvis.tools.builtin.browser import SnapshotTimeout, browser_session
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


# These tasks require the requested path as well as facts from the destination.
# Intermediate URLs are evidence for the scorer only.
COMPLEX_CASES = [
    (
        "anthology",
        "https://quotes.toscrape.com/",
        (
            "Start on the Quotes to Scrape home page. Use Next twice to reach page 3. "
            "Who wrote the first two quotes on that page? Give both full names."
        ),
        "https://quotes.toscrape.com/page/3/",
        ["pablo neruda", "ralph waldo emerson"],
        ["https://quotes.toscrape.com/", "https://quotes.toscrape.com/page/2/"],
    ),
    (
        "inventory",
        "https://books.toscrape.com/",
        (
            "From the Books to Scrape home page, open Sharp Objects. "
            "Give its UPC, price including tax and number of available copies."
        ),
        "https://books.toscrape.com/catalogue/sharp-objects_997/index.html",
        ["e00eb4fd7b871a48", "47.82", "20"],
        ["https://books.toscrape.com/"],
    ),
    (
        "essays",
        "https://www.python.org/doc/",
        (
            "On the Python website’s documentation page, follow Guido’s Essays under Advanced. "
            "Who signs the introduction and what word count range does it give for an essay?"
        ),
        "https://www.python.org/doc/essays/",
        ["guido van rossum", "500", "5000"],
        ["https://www.python.org/doc/"],
    ),
    (
        "exception",
        "https://www.iana.org/help/example-domains",
        (
            "On IANA’s Example Domains help page, follow IANA-managed Reserved Domains. "
            "Under Policy-reserved domains, which domains are the exception and which "
            "secretariat can release them?"
        ),
        "https://www.iana.org/domains/reserved",
        ["country-name.info", "governmental advisory committee", "secretariat"],
        ["https://www.iana.org/help/example-domains"],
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


def score(row, target, words, expected_language, via=()):
    """Check the delivered reply, independently of the actor and translation step."""
    answer = row.get("answer") or ""
    normalised = re.sub(r"(?<=\d),(?=\d{3}\b)", "", answer.casefold())
    row["facts_ok"] = all(
        re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", normalised) for word in words
    )
    row["navigation_ok"] = row.get("url") == target and row.get("steps", [])[-1:] == ["done"]
    if via:
        visits = iter(row.get("visited", []))
        row["path_ok"] = all(page in visits for page in via)
        row["navigation_ok"] = row["navigation_ok"] and row["path_ok"]
    row.update(language_result(answer, words, expected_language))
    row["passed"] = row["navigation_ok"] and row["facts_ok"] and row["language_ok"]


# Exact URLs keep the script exception independent of untrusted page parameters.
_PANEL_SCRIPTS = frozenset(
    {
        "https://www.nps.gov/common/commonspot/templates/assets/js/app.early.min.js?v=20230112",
        "https://www.nps.gov/common/commonspot/templates/js/global.js?v=20230112",
        "https://www.nps.gov/common/commonspot/templates/assets/js/app.late.min.js?v=20230112",
    }
)


def permitted_request(home, method, kind, url):
    """The production public HTTPS check still runs via route.fallback()."""
    if method != "GET":
        return False
    if kind == "stylesheet":
        return True
    site = urlsplit(home)
    target = urlsplit(url)
    if target.netloc not in {site.netloc, site.netloc.removeprefix("www.")}:
        return False
    if not target.query:
        return True
    return (
        kind == "script"
        and site.scheme == "https"
        and site.netloc == target.netloc
        and url in _PANEL_SCRIPTS
    )


def proxy_auth(proxy, challenge):
    if (
        challenge.get("source") == "Proxy"
        and challenge.get("origin") == proxy["server"]
        and challenge.get("scheme") == "basic"
        and challenge.get("realm") == "Jarvis"
    ):
        return {
            "response": "ProvideCredentials",
            "username": proxy["username"],
            "password": proxy["password"],
        }
    return {"response": "CancelAuth"}


def restrict_page(page, home, proxy):
    """Apply the eval restrictions on top of the desktop public HTTPS policy."""

    def confine(route):
        try:
            main = route.request.frame == page.main_frame
        except Error:
            # A popup's initial navigation can precede creation of its frame.
            main = False
        if main and permitted_request(
            home, route.request.method, route.request.resource_type, route.request.url
        ):
            route.fallback()
        else:
            route.abort()

    page.context.route("**/*", confine)
    # Playwright routing only handles the first request of a redirect chain.
    session = page.context.new_cdp_session(page)

    def check_hop(event):
        request = event["request"]
        params = {"requestId": event["requestId"]}
        if permitted_request(
            home, request["method"], event["resourceType"].lower(), request["url"]
        ):
            session.send("Fetch.continueRequest", params)
        else:
            session.send("Fetch.failRequest", dict(params, errorReason="BlockedByClient"))

    def authenticate(event):
        session.send(
            "Fetch.continueWithAuth",
            {
                "requestId": event["requestId"],
                "authChallengeResponse": proxy_auth(proxy, event["authChallenge"]),
            },
        )

    session.on("Fetch.requestPaused", check_hop)
    session.on("Fetch.authRequired", authenticate)
    session.send("Fetch.enable", {"handleAuthRequests": True})


def trial(case, model, seed, port, folder, searches, directory):
    pages = []
    if isinstance(case, Goal):
        name, url, question = case.name, case.home, case.question
        choices = GOALS + COMPACT_GOALS if case in COMPACT_GOALS else GOALS
        if case in RESEARCH_GOALS:
            choices = RESEARCH_GOALS
        entries = [(goal.site, goal.home) for goal in choices]
    else:
        name, url, question, target, words, *path = case
        entries = DIRECTORY
    cfg = actor_config(model, port, search=True)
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
            searches[query] = (entries, False) if directory else search_links(query)
        links, blocked = searches[query]
        row["blocked"] = blocked
        row["results"] = len(links)
        return links, blocked

    def fallback(query):
        if directory:
            return []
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

    proxy = {}

    def isolated(browser, path, **kw):
        proxy.update(kw["proxy"])
        kw.update(headless=True)
        context = launch(browser, path, **kw)
        if isinstance(case, Goal):

            def response_status(response):
                if response.request.is_navigation_request():
                    row["http_status"] = response.status

            page = context.pages[0]

            def failed_navigation(request):
                if request.is_navigation_request() and request.frame == page.main_frame:
                    code = request.failure or ""
                    row.setdefault("navigation_errors", []).append(
                        code if re.fullmatch(r"net::ERR_[A-Z_0-9]+", code) else "unknown"
                    )

            context.pages[0].on("response", response_status)
            context.pages[0].on("requestfailed", failed_navigation)
        return context

    visible_page = host.visible_page

    @contextmanager
    def confined(panel):
        with visible_page(panel) as page:
            restrict_page(page, url, proxy)
            yield page

    def deny(panel, detail, pump):
        row["confirmations"] += 1
        return False

    @contextmanager
    def record(*args, **kwargs):
        with browser_session(*args, seed=seed, **kwargs) as session:
            session.take_over = lambda: None  # Unattended runs never wait for real credentials.
            row["opened"] = session.page.url
            row["visited"] = [session.page.url]

            def remember(frame):
                if frame == session.page.main_frame:
                    row["visited"].append(frame.url)

            session.page.on("framenavigated", remember)
            if isinstance(case, Goal):
                snapshot = session.snapshot

                def observed_snapshot():
                    try:
                        tree = snapshot()
                    except SnapshotTimeout as exc:
                        row["snapshot_stage"] = exc.stage
                        row["snapshot_error"] = "TimeoutError"
                        raise
                    except Exception as exc:
                        row["snapshot_error"] = (
                            "page size"
                            if str(exc) == "Unsupported page size"
                            else type(exc).__name__
                        )
                        raise
                    pages.append(tree)
                    return tree

                session.snapshot = observed_snapshot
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
            patch.object(host, "visible_page", confined),
            patch.object(host.Panel, "ask", deny),
            patch.object(host, "browser_session", record),
        ):
            row["answer"] = engine.run_reply_engine(
                db, cfg, None, question, memory, quiet=True, desktop_source="chat"
            )
            row["request"] = question
            if isinstance(case, Goal):
                row["directory"] = directory
                row["readable_snapshots"] = len(pages)
                assess(row, case, pages)
            else:
                score(row, target or url, words, "en", *path)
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
        help="Supply a fixed directory of landing pages in place of live search",
    )
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument(
        "--generalisation", action="store_true", help="Run goal-only tasks on new sites"
    )
    suite.add_argument(
        "--compact", action="store_true", help="Run goal-only tasks on smaller homepages"
    )
    suite.add_argument("--research", action="store_true", help="Run goal-only research tasks")
    suite.add_argument("--complex", action="store_true", help="Run multi-step public tasks")
    args = parser.parse_args()
    cases = CASES
    if args.generalisation:
        cases = GOALS
    elif args.compact:
        cases = COMPACT_GOALS
    elif args.research:
        cases = RESEARCH_GOALS
    elif args.complex:
        cases = COMPLEX_CASES
    searches = {}
    with args.output.open("x") as stream:
        for model in ["gemma4:e2b", "gemma4:e4b"]:
            for seed in args.seeds:
                for case in cases:
                    with TemporaryDirectory() as folder:
                        row = trial(case, model, seed, args.port, folder, searches, args.directory)
                    print(json.dumps(row), file=stream, flush=True)
                    print("✅" if row["passed"] else "❌", model, seed, row["task"], flush=True)
