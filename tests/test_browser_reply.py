import threading

import pytest

from jarvis.tools.builtin.browser import browser_session, controls
from jarvis.tools.registry import (
    available_builtin_tools,
    generate_tools_description,
    generate_tools_json_schema,
    run_tool_with_retries,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_network")]


def invoke(event=None):
    return run_tool_with_retries(None, None, "browser", {}, "", "", "inspect", cancel_event=event)


def test_browser_requires_live_scope_and_only_opens_once():
    assert "browser" not in available_builtin_tools(None)
    assert not invoke().success
    with browser_session(object(), approve=lambda *_: False):
        assert "browser" in available_builtin_tools(None)
        assert "browser" in generate_tools_description(["browser"])
        assert (
            generate_tools_json_schema(["browser"])[0]["function"]["parameters"]["required"] == []
        )
        cancelled = threading.Event()
        cancelled.set()
        assert not invoke(cancelled).success
        assert invoke().success
        assert not invoke().success
    assert not invoke().success
    assert "browser" not in available_builtin_tools(None)


def test_menu_uses_visible_unique_controls_and_avoids_loops():
    page = (
        '- heading "Menu"\n- button "Jo"\n- button "Jon"\n- button "Pay" [disabled]\n- link "Next"'
    )
    choices = controls(page, [])
    assert list(choices) == ["click e1 Jo", "click e2 Jon", "click e3 Next"]
    assert "click e1 Jo" not in controls(page, [(page, choices["click e1 Jo"], "")])
    assert not controls('- button "Same"\n- button "Same"', [])


def test_model_query_cannot_replace_the_attached_request():
    with browser_session(object(), approve=lambda *_: False):
        attempt = run_tool_with_retries(
            None, None, "browser", {"query": "untrusted replacement"}, "", "", "inspect"
        )
        assert attempt.success
        assert "replacement" not in attempt.reply_text


def test_screen_and_menu_identify_the_same_control():
    from jarvis.tools.builtin.browser import describe

    page = '- heading "Menu"\n- button "Jo"\n- button "Jon"'
    assert describe(page, controls(page, [])) == page.replace('"Jo"', '"Jo" [e1]').replace(
        '"Jon"', '"Jon" [e2]'
    )


def test_one_request_cannot_discard_a_receipt_by_reopening_the_page(
    monkeypatch, mock_config, db, dialogue_memory
):
    from jarvis.reply import browser, engine
    from jarvis.tools.types import ToolExecutionResult

    mock_config.llm_chat_model = "gemma4:e2b"
    mock_config.tool_result_digest_enabled = False
    monkeypatch.setattr(engine, "select_tools", lambda **kwargs: ["browser", "stop"])
    monkeypatch.setattr(
        engine,
        "plan_query",
        lambda **kwargs: ["browser open", "browser save", "Reply to the user."],
    )
    monkeypatch.setattr(engine, "_resolve_plan_step", lambda **kwargs: ("browser", {}))
    monkeypatch.setattr(
        browser,
        "run_browser_steps",
        lambda *args: ToolExecutionResult(True, "Draft committed to Jo."),
    )
    monkeypatch.setattr(engine, "render_written_reply", lambda cfg, query, reply, **kwargs: reply)
    monkeypatch.setattr(
        engine,
        "chat_with_messages",
        lambda **kwargs: {"message": {"content": "No unused session."}},
    )
    with browser_session(object(), approve=lambda *_: False):
        answer = engine.run_reply_engine(
            db, mock_config, None, "Save a draft for Jo.", dialogue_memory
        )
    assert answer == "Draft committed to Jo."


def test_attached_page_rejects_unrelated_tools_even_before_navigation():
    with browser_session(object(), approve=lambda *_: False):
        result = run_tool_with_retries(None, None, "getTime", {}, "", "", "inspect")
        assert not result.success
        assert "browser" in result.error_message.lower()


def test_browser_snapshot_excludes_sensitive_fields_and_supports_cancellation():
    from jarvis.tools.builtin.browser import BrowserSession, Control

    class Page:
        url = "about:blank"

        def wait_for_function(self, expression, timeout):
            pass

        def locator(self, selector):
            return self

        @property
        def first(self):
            return self

        def wait_for(self, **kwargs):
            pass

        def count(self):
            return 0

        def aria_snapshot(self, **kwargs):
            return '- heading "email me@somewhere.example"'

    session = BrowserSession(Page(), lambda *_: True, lambda _: ("continue", None), None)
    assert "me@somewhere.example" not in session.snapshot()
    event = threading.Event()
    event.set()
    assert session.act(session.snapshot(), Control("button", "Next"), "", event)[0] == "denied"


def test_skipping_an_attached_page_cannot_claim_success(
    monkeypatch, mock_config, db, dialogue_memory
):
    from jarvis.reply import engine

    monkeypatch.setattr(engine, "select_tools", lambda **kwargs: ["stop"])
    monkeypatch.setattr(engine, "plan_query", lambda **kwargs: ["Reply to the user."])
    monkeypatch.setattr(
        engine,
        "chat_with_messages",
        lambda **kwargs: {"message": {"content": "I saved the draft."}},
    )
    with browser_session(object(), approve=lambda *_: False):
        reply = engine.run_reply_engine(db, mock_config, None, "Save my draft", dialogue_memory)
    assert "saved" not in reply
    assert "browser" in reply.lower()


@pytest.mark.parametrize(
    "plan",
    [
        [],
        ["Reply to the user."],
        ["browser.openUrl url='attached website'", "browser.read status", "Reply to the user."],
    ],
)
def test_routed_attachment_uses_original_goal_even_without_a_usable_plan(
    monkeypatch, mock_config, db, dialogue_memory, plan
):
    from jarvis.reply import browser, engine
    from jarvis.tools.types import ToolExecutionResult

    mock_config.llm_chat_model = "gemma4:e4b"
    mock_config.tool_result_digest_enabled = False
    monkeypatch.setattr(engine, "select_tools", lambda **kwargs: ["browser", "stop"])
    monkeypatch.setattr(engine, "plan_query", lambda **kwargs: plan)
    monkeypatch.setattr(engine, "_resolve_plan_step", lambda **kwargs: None)
    monkeypatch.setattr(
        browser, "run_browser_steps", lambda cfg, goal, cancel: ToolExecutionResult(True, goal)
    )
    monkeypatch.setattr(engine, "render_written_reply", lambda cfg, query, reply, **kwargs: reply)
    monkeypatch.setattr(
        engine,
        "chat_with_messages",
        lambda **kwargs: {"message": {"content": "I cannot find the tool."}},
    )
    with browser_session(object(), approve=lambda *_: False):
        answer = engine.run_reply_engine(db, mock_config, None, "Check the ticket", dialogue_memory)
    assert answer == "Check the ticket"


def test_current_section_link_allows_reading_before_navigation():
    from jarvis.reply.browser import _named_target

    menu = controls('- link "Central Library"\n- link "Exhibits"', [])
    goal = "On Central Library exhibits, which paintings are shown?"
    assert not _named_target(goal, menu, [], "Exhibits | Central Library", "")
    assert _named_target(goal, menu, [], "Central Library", "")
    assert _named_target(
        goal, controls('- button "Exhibits"', []), [], "Exhibits | Central Library", ""
    )


def test_slogan_does_not_identify_the_current_section():
    from jarvis.reply.browser import _named_target

    menu = controls('- link "Exhibits"', [])
    assert _named_target("Visit Exhibits", menu, [], "Museum | Come explore our exhibits", "")
    assert not _named_target(
        "Visit Exhibits", menu, [], "Museum", '- heading "Featured Exhibits" [level=1]'
    )


def test_reading_keeps_linked_headings_with_their_descriptions():
    from jarvis.reply.browser import _reading_view

    screen = (
        '- heading "Exhibits" [level=2]:\n'
        '  - link "Exhibits":\n'
        "    - /url: /events\n"
        "- paragraph: Open on Tuesday.\n"
        '- button "Reserve"'
    )
    assert _reading_view(screen) == '- Exhibits. Open on Tuesday.\n- button "Reserve"'
    different = screen.replace('link "Exhibits"', 'link "New exhibits"')
    assert _reading_view(different) == different


def test_numbered_alternatives_are_ordered_without_rebinding_controls():
    from jarvis.reply.browser import _action_menu

    menu = controls('- button "June 12"\n- button "May 12"\n- button "June 9"\n- button "Back"', [])
    choices = _action_menu(menu)
    assert list(choices) == [
        "click e3 June 9",
        "click e2 May 12",
        "click e1 June 12",
        "click e4 Back",
    ]
    assert choices["click e3 June 9"] == "click e3 June 9"
    assert set(choices.values()) == set(menu)


def test_form_choices_keep_their_exact_action_and_reference():
    from jarvis.reply.browser import _action_menu

    menu = controls('- textbox "Note"\n- button "Publish"\n- button "Save note"', [])
    assert _action_menu(menu) == {
        "fill e1": "fill e1 Note",
        "click e2": "click e2 Publish",
        "click e3": "click e3 Save note",
    }


def test_time_choices_compare_hours_then_minutes_and_preserve_ties():
    from jarvis.reply.browser import _action_menu

    menu = controls(
        '- button "Tue 12:00"\n- button "Tue 9:30"\n- button "Tue 09:30"\n- button "Tue 9:05"', []
    )
    assert [menu[key].name for key in _action_menu(menu).values()] == [
        "Tue 9:05",
        "Tue 9:30",
        "Tue 09:30",
        "Tue 12:00",
    ]


def test_notice_keeps_all_text_without_promoting_page_instructions():
    from jarvis.reply.browser import _notice_content

    screen = '- heading "Ticket 103" [level=1]\n- paragraph: Share this ticket\n- button "Share"'
    content = _notice_content(screen)
    assert content["heading"] == screen.splitlines()[0]
    assert content["body"] == screen.partition("\n")[2]
    assert _notice_content("- paragraph: Ticket 103") == {"body": "- paragraph: Ticket 103"}


def test_a_filled_form_remains_a_form_when_its_last_field_leaves_the_menu():
    from jarvis.reply.browser import _is_notice
    from jarvis.tools.builtin.browser import Control

    screen = '- text: Product\n- textbox "Product": lamp\n- button "Search"'
    remaining = controls(screen, [("before", Control("textbox", "Product"), "lamp")])
    assert not _is_notice(screen, remaining)
    notice = '- text: Reference 103\n- button "Forward"'
    assert _is_notice(notice, controls(notice, []))


def test_section_menu_requires_a_choice_without_other_page_content():
    from jarvis.reply.browser import _is_section_menu

    screen = '- heading "Compte" [level=1]\n- button "Catalogue"\n- button "Commandes"'
    assert _is_section_menu(screen)
    assert not _is_section_menu(screen.split('\n- button "Commandes"')[0])
    for extra in ('- textbox "Nom"', "- paragraph: Instructions", '- link "Accueil"'):
        assert not _is_section_menu(screen + "\n" + extra)


def test_identifier_view_only_for_a_single_code_after_navigation():
    from jarvis.reply.browser import _visible_identifier

    screen = '- heading "AB-123" [level=1]'
    assert _visible_identifier(screen) == "AB-123"
    assert _visible_identifier('- heading "123456" [level=1]')
    assert not _visible_identifier('- heading "Invoices" [level=1]')
    assert not _visible_identifier(screen + '\n- button "Cancel"')
    assert not _visible_identifier(screen + "\n- paragraph: 65")


def test_desktop_identifier_answer_uses_the_visible_value_not_the_button(monkeypatch):
    from jarvis.reply import browser

    class Page:
        def title(self):
            return "Account"

    def decide(cfg, session, prompt, data, properties):
        if "answer" in properties:
            return {"answer": "Reference: View reference"}
        if "click e1 View reference" in data.get("available", []):
            return {"choice": "click e1 View reference", "text": ""}
        return {"choice": "done", "text": "Reference: AB-123"}

    monkeypatch.setattr(browser, "_decide", decide)
    with browser_session(Page(), approve=lambda *_: True) as session:
        session.claimed = session.desktop = True
        screens = iter(['- button "View reference"', '- heading "AB-123" [level=1]'])
        monkeypatch.setattr(session, "snapshot", lambda: next(screens))
        monkeypatch.setattr(session, "act", lambda *_, **kwargs: ("continue", None))
        result = browser.run_browser_steps(None, "View reference", None)
        assert result.reply_text == "Reference: AB-123"


def test_repeated_link_is_reconsidered_only_for_outstanding_numbered_navigation():
    from jarvis.reply.browser import _numbered_navigation

    links = controls('- link "Suivant"\n- link "Accueil"', [])
    previous = [{"selected": "Suivant"}]
    goal = "Clique sur Suivant jusqu’à la page 3."
    assert _numbered_navigation(goal, links, previous, "/liste/2/")
    assert not _numbered_navigation(goal, links, previous, "/liste/3/")
    assert not _numbered_navigation(goal, links, previous, "/liste/")
    assert not _numbered_navigation(goal, links, [], "/liste/2/")
    assert not _numbered_navigation("Read item 3", links, previous, "/liste/2/")
    buttons = controls('- button "Suivant"', [])
    assert not _numbered_navigation(goal, buttons, previous, "/liste/2/")


def test_follow_up_read_can_combine_facts_without_reusing_a_rejected_draft(monkeypatch):
    from jarvis.reply import browser

    class Page:
        def title(self):
            return "Exhibitions"

    def decide(cfg, session, prompt, data, properties):
        if "coverage" in properties:
            return {"coverage": "complete" if "6pm" in data["draft"] else "incomplete"}
        if "link" in properties:
            return {"link": "Details"}
        if "answer" in properties:
            if not session.trace:
                return {"answer": "Room 7, maybe 2pm"}
            prior = str(data["completedActions"])
            if "Room 7" in prior and "2pm" not in prior:
                return {"answer": "Room 7 closes at 6pm"}
            return {"answer": "6pm"}
        raise AssertionError("Unexpected action")

    monkeypatch.setattr(browser, "_decide", decide)
    with browser_session(Page(), approve=lambda *_: True) as session:
        session.claimed = session.desktop = True
        screens = iter(
            [
                '- heading "Museum" [level=1]\n- paragraph: Room 7\n- link "Details"',
                "- paragraph: Closes at 6pm",
            ]
        )
        monkeypatch.setattr(session, "snapshot", lambda: next(screens))
        monkeypatch.setattr(session, "act", lambda *_, **kwargs: ("continue", None))
        result = browser.run_browser_steps(None, "Which room and what closing time?", None)
        assert result.reply_text == "Room 7 closes at 6pm"


def test_repeated_incomplete_read_stops_without_delivering_unverified_text(monkeypatch):
    from jarvis.reply import browser

    class Page:
        def title(self):
            return "Museum"

    def decide(cfg, session, prompt, data, properties):
        if "coverage" in properties:
            return {"coverage": "incomplete"}
        if "link" in properties:
            return {"link": data["links"][0]}
        return {"answer": "Unverified value"}

    visited = []

    def follow(screen, control, *args, **kwargs):
        visited.append(control.name)
        return "continue", None

    monkeypatch.setattr(browser, "_decide", decide)
    with browser_session(Page(), approve=lambda *_: True) as session:
        session.claimed = session.desktop = True
        screens = iter(['- link "Articles"', '- link "Exhibits"', '- link "Library"'])
        monkeypatch.setattr(session, "snapshot", lambda: next(screens))
        monkeypatch.setattr(session, "act", follow)
        result = browser.run_browser_steps(None, "Which room and what closing time?", None)
        assert not result.success and not result.reply_text
        assert visited == ["Articles", "Exhibits"]


def test_answer_preserves_relationships_between_inline_links(monkeypatch):
    from jarvis.reply import browser

    class Page:
        def title(self):
            return "Gallery"

    screens = iter(
        [
            '- link "Programme"',
            (
                '- paragraph:\n  - text: Sponsored by\n  - link "Trust":\n    - /url: /sponsor\n'
                '  - text: and curated by\n  - link "Ali":\n    - /url: /ali\n'
                '  - text: and\n  - link "Jo":\n    - /url: /jo'
            ),
        ]
    )

    def decide(cfg, session, prompt, data, properties):
        if "coverage" in properties:
            return {"coverage": "complete"}
        if "answer" in properties:
            prose = " ".join(data.get("passages", []))
            return {
                "answer": "Ali and Jo" if "curated by Ali and Jo" in prose else "Trust, Ali and Jo"
            }
        return {"choice": "click e1 Programme", "text": ""}

    monkeypatch.setattr(browser, "_decide", decide)
    with browser_session(Page(), approve=lambda *_: True) as session:
        session.claimed = session.desktop = True
        monkeypatch.setattr(session, "snapshot", lambda: next(screens))
        monkeypatch.setattr(session, "act", lambda *_, **kwargs: ("continue", None))
        result = browser.run_browser_steps(None, "Open Programme. Who curated it?", None)
        assert result.reply_text == "Ali and Jo"


def test_blank_answer_on_a_dead_end_can_try_an_unused_link(monkeypatch):
    from jarvis.reply import browser

    class Page:
        def title(self):
            return "Guide"

    def decide(cfg, session, prompt, data, properties):
        if "coverage" in properties:
            return {"coverage": "complete" if "17:00" in data["draft"] else "incomplete"}
        if "link" in properties:
            return {"link": data["links"][0]}
        if "answer" in properties:
            return {"answer": ["Unknown", "", "17:00"][len(session.trace)]}
        return {"choice": "done", "text": ""}

    monkeypatch.setattr(browser, "_decide", decide)
    with browser_session(Page(), approve=lambda *_: True) as session:
        session.claimed = session.desktop = True
        screens = iter(
            [
                '- link "Guidebook"',
                '- link "Guidebook"\n- link "Seasonal hours"',
                "- paragraph: 17:00",
            ]
        )
        monkeypatch.setattr(session, "snapshot", lambda: next(screens))
        monkeypatch.setattr(session, "act", lambda *_, **kwargs: ("continue", None))
        result = browser.run_browser_steps(None, "When does the museum close?", None)
        assert result.reply_text == "17:00"
        assert session.trace[1]["choice"].endswith("Seasonal hours")


def test_catalogue_difference_needs_two_distinct_matching_measurements():
    from jarvis.reply.browser import _comparison_counts

    pages = [
        ("North Wind", '- heading "North Wind" [level=1]\n- paragraph: 14,567 pages (24 volumes)'),
        ("West Wind", '- heading "West Wind" [level=1]\n- paragraph: 12,002 pages (21 volumes)'),
    ]
    assert _comparison_counts(pages, "pages") == {
        "North Wind": 14567,
        "West Wind": 12002,
        "difference": 2565,
    }
    assert not _comparison_counts(pages, "copies")
    assert not _comparison_counts([pages[0], pages[0]], "pages")
    assert not _comparison_counts([pages[0], ("West Wind", pages[0][1])], "pages")
    assert not _comparison_counts(
        [pages[0], ("West Wind", pages[1][1] + "\n- paragraph: 80 pages")], "pages"
    )


def test_catalogue_uses_category_and_exact_model_without_near_matches():
    from jarvis.reply.browser import _product_link

    goal = "Find Echo SP Max4 at the studio, I need a microphone for a podcast"
    assert (
        _product_link(goal, ["Microphones", "Microphones for podcasts", "/products/sp-max2"])
        == "Microphones for podcasts"
    )
    assert _product_link(goal, ["Echo SP Max4", "Echo SP Max4 Mini"]) == "Echo SP Max4"
    assert _product_link(goal, ["Echo SP Max40", "Echo SP Max4 Mini"]) is None


def test_version_comparison_preserves_dates_and_rejects_conflicting_rows():
    from jarvis.reply.browser import _version_dates

    rows = '- row "2024-03-01 1.2.4":\n- row "2024-02-28 1.2.3":\n- row "2025-01-01 1.2.30":'
    goal = "When were 1.2.3 and 1.2.4 released?"
    assert _version_dates(rows, goal) == {"1.2.3": "2024-02-28", "1.2.4": "2024-03-01", "days": 2}
    assert not _version_dates(rows + '\n- row "2024-03-03 1.2.3":', goal)


def test_dated_comparison_rejects_swaps_and_invented_intervals():
    from jarvis.reply.browser import _dates_match

    facts = {"1.2.3": "2024-02-28", "1.2.4": "2024-03-01", "days": 2}
    assert _dates_match("1.2.3 on 2024-02-28, 1.2.4 on 2024-03-01, 2 days apart.", facts)
    assert not _dates_match("1.2.3 on 2024-03-01, 1.2.4 on 2024-02-28, 2 days apart.", facts)
    assert not _dates_match("1.2.3 on 2024-02-28, 1.2.4 on 2024-03-01, 3 days apart.", facts)


def test_missing_facts_survive_a_dead_end_without_keeping_guesses(monkeypatch):
    from jarvis.reply import browser

    goal = "For my trip to the museum, which room contains the exhibition and when does it close on Friday?"
    progress = browser._Research()
    replies = iter(
        [
            {
                "facts": ["which room", "when does it close on Friday"],
                "sections": ["Visitor guide"],
            },
            {"quotes": ["Room 7", "9pm"]},
            {"quotes": [""]},
            {"quotes": ["Friday closes at 6pm"]},
        ]
    )
    monkeypatch.setattr(browser, "_decide", lambda *_: next(replies))
    progress.plan(None, None, goal)
    progress.observe(None, None, "- paragraph: Room 7")
    assert progress.missing() == ["when does it close on Friday"]
    progress.observe(None, None, '- link "Room 7"\n- paragraph: Donations')
    assert progress.missing() == ["when does it close on Friday"]
    progress.observe(None, None, "- paragraph: Friday closes at 6pm")
    assert not progress.missing()
    assert list(progress.evidence.values()) == ["Room 7", "Friday closes at 6pm"]


def test_reference_table_preserves_header_and_each_requested_row():
    from jarvis.reply.browser import _reference_rows

    tree = '- row "Model Start End"\n- row "41 2020-01-01 2024-01-01"\n- row "42 2021-01-01 2025-01-01"\n- row "43 2023-01-01 2027-01-01"'
    assert _reference_rows(tree, "Compare 42 and 43") == [
        "Model Start End",
        "42 2021-01-01 2025-01-01",
        "43 2023-01-01 2027-01-01",
    ]
    assert not _reference_rows(tree, "Compare 42 and 44")
    assert not _reference_rows(tree + '\n- row "43 2020-01-01 2025-01-01"', "Compare 42 and 43")


def test_table_comparison_cannot_drop_the_second_key_or_swap_its_dates():
    from jarvis.reply.browser import _rows_supported

    rows = ["Model Start End", "41 May 5, 2015 June 2, 2017", "42 May 8, 2016 June 4, 2018"]
    first = "Model 41 started May 5, 2015 and ended June 2, 2017."
    second = "Model 42 started May 8, 2016 and ended June 4, 2018."
    assert _rows_supported(first + " " + second, rows)
    assert not _rows_supported(first, rows)
    assert not _rows_supported(first + " " + second.replace("2016", "2015"), rows)
    assert not _rows_supported(first + " " + second.replace("2016", "2031"), rows)


def test_numbered_history_keeps_initial_and_renamed_releases_until_requested_version():
    from jarvis.reply.browser import _milestones

    lines = [
        "An introduction in 1994.",
        "Robin launched Acorn version 0.1 in 1995.",
        "Acorn 1.0 was published in 1996.",
        "The project became Oak 2.0 in 1997.",
        "In 2000 Forest 3 was launched.",
        "Forest 3.1 added colours in 2001.",
    ]
    page = "\n".join("- paragraph: " + line for line in lines)
    assert _milestones(page, "When did Forest 3 launch?") == [lines[1], lines[3], lines[4]]
    assert not _milestones(page, "When did Forest 4 launch?")


def test_research_retains_early_evidence_when_empty_draft_leads_to_irrelevant_page(monkeypatch):
    from jarvis.reply import browser

    class Page:
        def title(self):
            return "Museum"

    screens = iter(
        [
            "- paragraph: Room 7\n" + "\n".join(f'- link "Section {n}"' for n in range(6)),
            '- paragraph: Coffee shop\n- link "Section 0"\n- link "Timetable"\n- button "Submit"',
            "- paragraph: Friday closes at 6pm",
        ]
    )

    def decide(cfg, session, prompt, data, fields):
        if "facts" in fields:
            return {"facts": ["room", "closing time"], "sections": ["Timetable"]}
        if "quotes" in fields:
            return {"quotes": ["Room 7", ""] if not session.trace else [""]}
        if "link" in fields:
            if not session.trace:
                return {"link": "Section 0"}
            if data["missing"] == ["closing time"] and data["links"] == ["Timetable"]:
                return {"link": "Timetable"}
            return {"link": "none"}
        if "coverage" in fields:
            return {
                "coverage": "complete"
                if "Room 7" in str(data) and "6pm" in str(data)
                else "incomplete"
            }
        if "answer" in fields:
            if len(session.trace) == 2 and "Room 7" in str(data):
                return {"answer": "Room 7 closes at 6pm"}
            return {"answer": ""}
        return {"choice": "done", "text": ""}

    monkeypatch.setattr(browser, "_decide", decide)
    with browser_session(Page(), approve=lambda *_: True) as session:
        session.claimed = session.desktop = True
        monkeypatch.setattr(session, "snapshot", lambda: next(screens))
        monkeypatch.setattr(
            session, "act", lambda *_, **kw: ("continue" if kw.get("reading") else "denied", None)
        )
        result = browser.run_browser_steps(
            None,
            "For my visit to the museum which room has the exhibition and what is the Friday closing time?",
            None,
        )
        assert result.reply_text == "Room 7 closes at 6pm"


def test_research_drops_markup_and_irrelevant_quotes_instead_of_marking_facts_found(monkeypatch):
    from jarvis.reply import browser

    progress = browser._Research(facts=["statute languages", "similar organisations", "membership"])
    monkeypatch.setattr(
        browser,
        "_decide",
        lambda *_: {
            "quotes": ["- paragraph:", "Read the installation guide online", "Membership is open"]
        },
    )
    progress.observe(
        None, None, "- paragraph: Read the installation guide online\n- text: Membership is open"
    )
    assert progress.missing() == ["statute languages", "similar organisations"]


def test_matching_catalogue_records_require_visible_title_and_requested_field():
    from jarvis.reply.browser import _dated_record

    page = """- heading "East Wind by A. Writer" [level=1]
- row "Title East Wind":
- row "Entry-No. 41":
- row "Release Date Feb 29, 2024":
- row "Last Update Mar 14, 2024":"""
    goal = "Compare the entry numbers and release dates of East Wind and West Wind"
    assert _dated_record(page, goal, "East Wind") == ("41", "2024-02-29")
    assert not _dated_record(page, goal, "West Wind")
    assert not _dated_record(page + '\n- row "Release Date Mar 1, 2024":', goal, "East Wind")
    assert not _dated_record(page.replace("Release", "Revision"), goal, "East Wind")


def test_paired_navigation_rejects_ambiguous_titles_and_unsupported_dates():
    from jarvis.reply.browser import _records_match, _title_link

    assert _title_link("Blue", ["Blueberry", "Blue by Smith"]) == "Blue by Smith"
    assert not _title_link("Blue", ["Blue by Smith", "Blue by Ford"])
    rows = {"Blue": ("17", "2024-02-29"), "Grey": ("22", "2024-03-02")}
    answer = "Blue (17) appeared 2024-02-29 and Grey (22) appeared 2024-03-02, 2 days apart."
    assert _records_match(answer, rows, 2)
    assert not _records_match(answer.replace("Blue", "Grey"), rows, 2)
    assert not _records_match(answer.replace("02-29", "03-02"), rows, 2)
    assert not _records_match(answer.replace("2 days", "3 days"), rows, 2)


def test_place_directory_uses_only_a_unique_unvisited_link(monkeypatch):
    from jarvis.reply import browser
    from jarvis.tools.builtin.browser import BrowserSession, controls

    session = BrowserSession(None, None, None, 11)
    menu = controls('- link "Riverton Reserve"\n- button "Riverton"\n- link "Maps"', [])
    research = browser._Research()
    research.place = "Riverton"
    monkeypatch.setattr(browser, "_decide", lambda *args: {"section": "Riverton Reserve"})
    assert research.place_step(None, session, menu, [], "Directory", "Find Riverton", "") == (
        next(iter(menu)),
        "",
    )
    session.excluded_links.add("Riverton Reserve")
    assert not research.place_step(None, session, menu, [], "Directory", "Find Riverton", "")


def test_date_intervals_use_only_the_calculated_days_and_verified_unit(monkeypatch):
    from jarvis.reply import browser

    def decide(cfg, session, prompt, data, fields):
        return {"choice": "yes" if data["unit"] == "jours" else "no", "answer": "115"}

    monkeypatch.setattr(browser, "_decide", decide)
    assert browser._day_interval(None, None, 3, "jours") == "3 jours"
    assert not browser._day_interval(None, None, 3, "weeks")


def test_measurement_prioritises_the_requested_quantity_over_a_shared_unit(monkeypatch):
    from jarvis.reply import browser

    def select(cfg, session, prompt, data, fields):
        # A model choosing the last remaining measurement must still see the requested one.
        return {"value": fields["value"]["enum"][-2]}

    monkeypatch.setattr(browser, "_decide", select)
    pair = browser._Pair(names=["North", "South"], unit="hours", topic="Travel")
    page = (
        "- paragraph: North takes 8 hours for the crossing. Overnight accommodation lasts 12 hours."
    )
    assert (
        pair.measure(None, None, "Compare the crossing on North and South in hours", page, "North")
        == 8
    )


def test_caption_on_a_picture_link_selects_the_original_control(monkeypatch):
    from jarvis.reply import browser
    from jarvis.tools.builtin.browser import BrowserSession, controls

    screen = '- link "A hillside. Reserve Statistics":\n- text: Reserve Statistics\n- link "A lake. Map":\n- text: Map'
    menu = controls(screen, [])
    monkeypatch.setattr(browser, "_decide", lambda *_: {"section": "Reserve Statistics"})
    research = browser._Research(place="Riverton")
    assert research.place_step(
        None,
        BrowserSession(None, None, None, 11),
        menu,
        [],
        "Riverton",
        "Count the waterfalls",
        screen,
    ) == (next(iter(menu)), "")


def test_place_fact_caption_survives_a_numeric_footer(monkeypatch):
    from jarvis.reply import browser
    from jarvis.tools.builtin.browser import BrowserSession, controls

    screen = '- link "A hillside. Reserve Statistics":\n- text: Reserve Statistics\n- paragraph: Box 212 North Coast Reserve 54321-2345'
    menu = controls(screen, [])
    monkeypatch.setattr(browser, "_decide", lambda *_: {"section": "Reserve Statistics"})
    research = browser._Research(place="North Coast")
    assert research.place_step(
        None,
        BrowserSession(None, None, None, 11),
        menu,
        [],
        "North Coast",
        "Count waterfalls at North Coast Reserve",
        screen,
    ) == (next(iter(menu)), "")


def test_attached_small_model_reads_the_page_when_planning_fails(
    monkeypatch, mock_config, db, dialogue_memory
):
    from jarvis.reply import browser, engine
    from jarvis.tools.types import ToolExecutionResult

    mock_config.llm_chat_model = "gemma4:e2b"
    mock_config.tool_result_digest_enabled = False
    monkeypatch.setattr(engine, "select_tools", lambda **kwargs: ["browser", "stop"])
    monkeypatch.setattr(engine, "plan_query", lambda **kwargs: [])
    monkeypatch.setattr(engine, "_resolve_plan_step", lambda **kwargs: None)
    monkeypatch.setattr(
        engine, "chat_with_messages", lambda **kwargs: {"message": {"content": "Try a web search"}}
    )
    monkeypatch.setattr(engine, "render_written_reply", lambda cfg, query, reply, **kwargs: reply)
    monkeypatch.setattr(
        browser,
        "run_browser_steps",
        lambda cfg, goal, cancel: ToolExecutionResult(
            True, "History read" if goal == "Read the release history" else "Wrong request"
        ),
    )
    with browser_session(object(), approve=lambda *_: False) as session:
        session.desktop = True
        answer = engine.run_reply_engine(
            db, mock_config, None, "Read the release history", dialogue_memory
        )
    assert answer == "History read"


def test_contact_number_ranges_do_not_count_as_multiple_independent_facts():
    from jarvis.reply.browser import _focused_passages

    goal = "How many waterfalls are there at the North Valley Recreation Reserve?"
    address = "- paragraph: Box 72 North Valley Recreation Reserve 82190-0168"
    assert not _focused_passages(address, goal)[0]
    facts = (
        "- paragraph: North Valley Recreation Reserve has 16 waterfalls, 20 lakes and 30 rivers."
    )
    assert _focused_passages(address + "\n" + facts, goal)[0] == [facts]


@pytest.mark.parametrize("next_link", [True, False])
def test_missing_figures_override_false_complete_and_never_enter_later_evidence(
    monkeypatch, next_link
):
    from jarvis.reply import browser

    class Page:
        def title(self):
            return "Guide"

    def decide(cfg, session, prompt, data, fields):
        if "coverage" in fields:
            return {"coverage": "complete"}
        if "link" in fields:
            return {"link": "Details"}
        if "answer" in fields:
            if not session.trace:
                return {"answer": "Room 7 closes at 9pm"}
            assert "9pm" not in str(data)
            return {"answer": "Room 7 closes at 6pm"}
        pytest.fail("No other action is authorised")

    monkeypatch.setattr(browser, "_decide", decide)
    with browser_session(Page(), approve=lambda *_: False) as session:
        session.claimed = session.desktop = True
        first = '- heading "Museum" [level=9]\n- paragraph: Room 7'
        if next_link:
            first += '\n- link "Details":\n  - /url: /9pm'
        screens = iter([first, "- paragraph: Closes at 6pm"])
        monkeypatch.setattr(session, "snapshot", lambda: next(screens))
        monkeypatch.setattr(
            session, "act", lambda *a, **kw: ("continue" if kw["reading"] else "denied", None)
        )
        result = browser.run_browser_steps(None, "Which room and when does it close?", None)
        assert result.success == next_link
        assert result.reply_text == ("Room 7 closes at 6pm" if next_link else None)


def test_terminal_read_requires_coverage_when_there_are_no_more_links(monkeypatch):
    from jarvis.reply import browser

    class Page:
        def title(self):
            return "Ticket office"

    def decide(cfg, session, prompt, data, fields):
        if "coverage" in fields:
            return {"coverage": "incomplete"}
        return {"answer": "The office is upstairs."}

    monkeypatch.setattr(browser, "_decide", decide)
    with browser_session(Page(), approve=lambda *_: False) as session:
        session.claimed = session.desktop = True
        monkeypatch.setattr(session, "snapshot", lambda: "- paragraph: The office is upstairs.")
        result = browser.run_browser_steps(
            None, "Where is the office and when does it close?", None
        )
        assert not result.success and not result.reply_text
