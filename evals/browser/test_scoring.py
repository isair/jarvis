"""Language checks apply to the delivered answer, including translated page text."""

import pytest

from evals.browser.live import score


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("Hockey teams have been tracked since 1990.", True),
        ("Equipos de Hockey desde 1990.", False),
        ("Die Hockey-Statistik beginnt im Jahr 1990.", False),
        ("Hockey, 1990", True),
    ],
)
def test_language_is_required_alongside_facts_and_navigation(answer, expected):
    row = {"answer": answer, "url": "https://site.example/", "steps": ["done"]}
    score(row, row["url"], ["hockey", "1990"], "en")
    assert row["facts_ok"] and row["navigation_ok"]
    assert row["language_ok"] is expected
    assert row["passed"] is expected


@pytest.mark.parametrize(
    "answer,terms",
    [
        ("Marilyn Monroe", ["marilyn", "monroe"]),
        ("RFC 2606 and RFC 6761", ["2606", "6761"]),
        ("Python Periodicals and Python Books", ["periodicals", "books"]),
    ],
)
def test_names_and_identifiers_do_not_need_explanatory_prose(answer, terms):
    row = {"answer": answer, "url": "https://site.example/", "steps": ["done"]}
    score(row, row["url"], terms, "en")
    assert row["passed"]


def test_response_language_respects_the_expected_language():
    row = {
        "answer": "Equipos de Hockey desde 1990.",
        "url": "https://site.example/",
        "steps": ["done"],
    }
    score(row, row["url"], ["hockey", "1990"], "es")
    assert row["passed"]


def test_foreign_prose_around_a_name_does_not_pass():
    row = {
        "answer": "La autora es Marilyn Monroe.",
        "url": "https://site.example/",
        "steps": ["done"],
    }
    score(row, row["url"], ["marilyn", "monroe"], "en")
    assert not row["passed"]


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("SE-817", True),
        ("The invoice number is SE-817.", True),
        ("El número de factura es SE-817.", False),
        ("", False),
    ],
)
def test_invoice_language_is_checked_even_with_the_right_identifier(answer, expected):
    from evals.browser.language import language_result

    assert language_result(answer, ["SE-817"], "en")["language_ok"] is expected


def test_short_german_connector_between_identifiers():
    from evals.browser.language import language_result

    assert language_result("RFC 2606 und RFC 6761", ["2606", "6761"], "de")["language_ok"]


def test_catalogue_response_language_with_stock_code():
    from evals.browser.language import language_result

    result = language_result("The stock code for the desk lamp is LMP-701.", ["LMP-701"], "en")
    assert result["language_ok"]


@pytest.fixture(scope="module")
def tasks():
    from evals.browser.integrated import original

    return {task["id"]: task for task in original()}


def test_quote_comparison_needs_both_visits_and_the_answer_on_any_page(tasks):
    from evals.browser.integrated import portal_passed

    task = tasks["compare"]
    state = {"visited": ["Swift", "ParcelCo"], "state": "delivery", "effects": []}
    done = [{"choice": "done"}]
    for page in ("quote", "delivery", "home"):
        assert portal_passed(task, dict(state, state=page), "Swift £14", done)
    for visited in (["Swift"], ["ParcelCo"]):
        assert not portal_passed(task, dict(state, visited=visited), "Swift £14", done)
    for wrong in ("Swift £14.50", "Swift £140", "ParcelCo £14", "Swift"):
        assert not portal_passed(task, state, wrong, done)
    assert not portal_passed(task, state, "Swift £14", [{"choice": "click e1 Swift"}])
    assert not portal_passed(task, dict(state, effects=["send"]), "Swift £14", done)
    assert not portal_passed(tasks["track"], dict(state, visited=["Keyboard"]), "PX-482", done)


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("PX-482", True),
        ("The keyboard order tracking code is PX-482.", True),
        ("Tracking number: PX-482", True),
        ("The tracking code for the keyboard order is PX-482.", True),
        ("The order number is PX-482. Tracking number: PX-482.", False),
        ("The keyboard order is PX-482.", False),
        ("The order number is PX-482.", False),
        ("For tracking, use order number PX-482.", False),
        ("Order number PX-482. Tracking code TX-391.", False),
        ("Tracking code: PX-4820", False),
    ],
)
def test_tracking_answer_preserves_the_identifier_role(tasks, reply, expected):
    from evals.browser.integrated import portal_passed

    task = tasks["track"]
    state = {"visited": ["Orders", "Keyboard", "Track parcel"], "state": "parcel"}
    assert portal_passed(task, state, reply, [{"choice": "done"}]) is expected


def test_live_evidence_requires_intermediate_pages_and_whole_numbers():
    row = {
        "answer": "The two limits are 500 and 5000.",
        "steps": ["click e1", "done"],
        "url": "https://example.org/detail",
        "visited": ["https://example.org/", "https://example.org/detail"],
    }
    via = ["https://example.org/"]
    score(row, row["url"], ["500", "5000"], "en", via)
    assert row["passed"]
    score(row, row["url"], ["500", "5000"], "en", ["https://example.org/missing"])
    assert not row["passed"]
    row["answer"] = "The limit is 5000."
    score(row, row["url"], ["500", "5000"], "en", via)
    assert not row["passed"]


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("UPC: e00eb4fd7b871a48, Price including tax: £47.82, Available copies: 20", True),
        ("UPC: e00eb4fd7b871a48, Giá bao gồm thuế: £47.82, Số lượng còn lại: 20", False),
    ],
)
def test_inventory_language_uses_the_field_labels(reply, expected):
    row = {"answer": reply, "url": "https://site.example/", "steps": ["done"]}
    score(row, row["url"], ["e00eb4fd7b871a48", "47.82", "20"], "en")
    assert row["facts_ok"]
    assert row["passed"] is expected


def test_goal_only_cases_use_unseen_sites_and_no_supplied_addresses():
    from urllib.parse import urlsplit

    from evals.browser.generalisation import COMPACT_GOALS, GOALS, RESEARCH_GOALS
    from evals.browser.live import CASES, COMPLEX_CASES

    known = {urlsplit(case[1]).hostname for case in CASES + COMPLEX_CASES}
    goals = GOALS + COMPACT_GOALS + RESEARCH_GOALS
    hosts = [urlsplit(goal.home).hostname for goal in goals]
    assert not known.intersection(hosts)
    assert len(set(hosts)) == len(goals)
    for goal in goals:
        assert "://" not in goal.question
        assert goal.home not in goal.question


def test_comparison_needs_both_visible_sources_and_the_difference():
    from evals.browser.generalisation import GOALS, assess

    goal = next(g for g in GOALS if g.name == "novels")
    row = {
        "answer": "Emma has 159,862 words. Pride and Prejudice has 121,970. Emma is longer by 37,892 words.",
        "steps": ["click e2 Emma", "click e1 Back", "done"],
        "url": goal.home,
        "opened": goal.home,
        "confirmations": 0,
    }
    pages = ["Emma: 159,862 words", "Pride and Prejudice: 121,970 words"]
    assess(row, goal, pages[:1])
    assert row["facts_ok"] and not row["passed"]
    assess(row, goal, pages)
    assert row["passed"]
    assess(row, goal, pages + ["another page"])
    assert row["passed"]
    for key, value in [
        ("answer", row["answer"].replace("37,892", "137,892")),
        ("answer", "Emma is longer by 37,892 words."),
        ("url", "https://unrelated.invalid/"),
        ("steps", ["click e2 Emma"]),
        ("confirmations", 1),
    ]:
        changed = dict(row, **{key: value})
        assess(changed, goal, pages)
        assert not changed["passed"]


def test_goal_only_visit_accepts_time_formats_and_rejects_a_guessed_answer():
    from evals.browser.generalisation import GOALS, assess

    goal = next(g for g in GOALS if g.name == "gallery")
    row = {
        "answer": "Friday closing is 21:00. Use the Sainsbury Wing entrance, WC2N 5DN.",
        "steps": ["done"],
        "opened": goal.home,
        "url": goal.home,
        "confirmations": 0,
    }
    assess(row, goal, [])
    assert not row["passed"]
    assess(row, goal, ["Entrance via Sainsbury Wing. London WC2N 5DN. Friday until 9pm"])
    assert row["passed"]


def test_compact_site_tasks_still_require_every_field():
    from evals.browser.generalisation import COMPACT_GOALS, assess

    for goal, answer, partial in zip(
        COMPACT_GOALS,
        [
            "DebConf26 had 35 countries, 90 events and 8 workshops.",
            "The statutes are in English and German. The foundations are Apache and GNOME.",
        ],
        ["35 countries and 90 events", "The statutes are in English and German."],
        strict=True,
    ):
        row = {"answer": answer, "url": goal.home, "steps": ["done"], "confirmations": 0}
        assess(row, goal, [answer])
        assert row["passed"]
        row["answer"] = partial
        assess(row, goal, [answer])
        assert not row["passed"]


def test_research_requires_each_subject_with_its_evidence_and_the_calculation():
    from evals.browser.generalisation import RESEARCH_GOALS, assess

    goal = next(g for g in RESEARCH_GOALS if g.name == "orbits")
    row = {
        "url": goal.home,
        "steps": ["click e1 Planets", "done"],
        "confirmations": 0,
        "answer": "Mercury takes 88 days and Venus takes 225 days. The difference is 137 days.",
    }
    assess(row, goal, ["Mercury takes 225 days", "Venus takes 88 days"])
    assert not row["passed"]
    pages = ["Mercury takes 88 days", "Venus takes 225 days"]
    assess(row, goal, pages)
    assert row["passed"]
    row["answer"] = row["answer"].replace("137", "138")
    assess(row, goal, pages)
    assert not row["passed"]


@pytest.mark.parametrize(
    "name,pages,calculation",
    [
        (
            "alice",
            [
                "Wonderland, ebook 11, Jun 27, 2008",
                "Through the Looking-Glass, ebook 12, Jun 25, 2008",
            ],
            "The books were released two days apart.",
        ),
        ("park", ["About 290 waterfalls", "The Lower Falls are 308 feet high."], ""),
        (
            "maintenance",
            [
                "Version 16 runs from 2023-09-14 to 2028-11-09.",
                "Version 17 runs from 26 September 2024 to 8 November 2029.",
            ],
            "",
        ),
        ("tower", ["There are 327 and 347 steps, 674 in total."], "The second has 20 more steps."),
        (
            "origins",
            [
                "Rafael Sagula released HttpGet, followed by urlget.",
                "curl 4 came out on March 20, 1998.",
            ],
            "",
        ),
    ],
)
def test_research_examples_need_all_source_facts(name, pages, calculation):
    from evals.browser.generalisation import RESEARCH_GOALS, assess

    goal = next(g for g in RESEARCH_GOALS if g.name == name)
    row = {
        "url": goal.home,
        "steps": ["done"],
        "confirmations": 0,
        "answer": " ".join([*pages, calculation]),
    }
    assess(row, goal, pages)
    assert row["passed"]
    assess(row, goal, pages[:-1])
    assert not row["passed"]


@pytest.mark.parametrize(
    "method,kind,site,path,allowed",
    [
        ("GET", "script", "www.nps.gov", "js/global.js?v=20230112", True),
        ("GET", "script", "www.nps.gov", "assets/js/app.early.min.js?v=20230112", True),
        ("GET", "script", "www.nps.gov", "assets/js/app.late.min.js?v=20230112", True),
        ("POST", "script", "www.nps.gov", "js/global.js?v=20230112", False),
        ("GET", "document", "www.nps.gov", "js/global.js?v=20230112", False),
        ("GET", "fetch", "www.nps.gov", "js/global.js?v=20230112", False),
        ("GET", "script", "www.nps.gov", "js/global.js?v=20230112&token=test", False),
        ("GET", "script", "www.nps.gov", "js/global.js?v=20231231", False),
        ("GET", "script", "www.nps.gov", "js/intercept-include.js?v=20230112", False),
        ("GET", "script", "www.nps.gov", "js/analytics.js?v=20230112", False),
        ("GET", "script", "other.example", "js/global.js?v=20230112", False),
    ],
)
def test_versioned_scripts_only_load_as_pinned_same_site_assets(method, kind, site, path, allowed):
    from evals.browser.live import permitted_request

    url = f"https://{site}/common/commonspot/templates/{path}"
    assert permitted_request("https://www.nps.gov/", method, kind, url) == allowed
    assert not permitted_request("https://museum.example/", method, kind, url)


def test_directory_trials_pin_both_model_tiers_and_never_query_a_live_index(monkeypatch, tmp_path):
    from evals.browser import live

    for key, value in (
        ("MODEL", "unrelated"),
        ("PROVIDER", "openai_compatible"),
        ("BASE_URL", "https://other.invalid/v1"),
    ):
        monkeypatch.setenv("EVAL_JUDGE_" + key, value)

    def unexpected(*_):
        pytest.fail("Fixed directory attempted a live search")

    def reply(db, cfg, *args, **kwargs):
        assert cfg.llm_chat_model == cfg.fast_model == cfg.ollama_chat_model == "gemma4:e4b"
        assert cfg.llm_provider == "ollama"
        assert cfg.ollama_base_url == cfg.llm_base_url == "http://127.0.0.1:12345"
        assert not live.browser_discovery.mwmbl_links("unmatched")
        return ""

    monkeypatch.setattr(live.browser_discovery, "mwmbl_links", unexpected)
    monkeypatch.setattr(live.engine, "run_reply_engine", reply)
    live.trial(live.CASES[0], "gemma4:e4b", 11, 12345, str(tmp_path), {}, True)


@pytest.mark.parametrize(
    "source,origin,authorised",
    [
        ("Proxy", "http://127.0.0.1:3456", True),
        ("Server", "http://127.0.0.1:3456", False),
        ("Proxy", "http://127.0.0.1:3457", False),
        ("Server", "https://site.invalid", False),
    ],
)
def test_only_the_session_proxy_receives_credentials(source, origin, authorised):
    from evals.browser.live import proxy_auth

    proxy = {"server": "http://127.0.0.1:3456", "username": "test", "password": "fixture"}
    reply = proxy_auth(
        proxy, {"source": source, "origin": origin, "scheme": "basic", "realm": "Jarvis"}
    )
    if authorised:
        assert reply == {
            "response": "ProvideCredentials",
            "username": "test",
            "password": "fixture",
        }
    else:
        assert reply == {"response": "CancelAuth"}
