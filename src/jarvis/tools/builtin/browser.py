"""One explicitly supplied Playwright page, with host policy checks before each action."""

import json
import re
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from ...debug import debug_log
from ...utils.redact import scrub_secrets
from ..base import Tool
from ..types import ToolExecutionResult


class SignInRequired(Exception):
    """Stop before reading an authentication page."""


@contextmanager
def chromium(*, executable_path=None):
    """Start the local Playwright engine only for an explicitly attached workflow."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=executable_path)
        try:
            yield browser
        finally:
            browser.close()


@contextmanager
def isolated_page(browser):
    """One disposable context. Hosts must explicitly fulfil authorised requests."""
    context = browser.new_context(service_workers="block", accept_downloads=False)
    try:
        context.route("**/*", lambda route: route.abort())
        yield context.new_page()
    finally:
        context.close()


@dataclass(frozen=True)
class Control:
    role: str
    name: str

    @property
    def action(self):
        return "fill" if self.role == "textbox" else "click"


def controls(snapshot, history):
    """Resolve only unambiguous, enabled controls on the current screen."""
    found = []
    for line in snapshot.splitlines():
        match = re.match(r'^\s*- (button|textbox|link) ("(?:[^"\\]|\\.)+")(.*)$', line)
        if not match or "[disabled]" in match[3]:
            continue
        try:
            name = json.loads(match[2])
        except ValueError:
            continue
        if len(name) <= 160:
            found.append(Control(match[1], name))
    menu = {}
    for index, (control, count) in enumerate(Counter(found).items(), 1):
        if count != 1 or any(old == snapshot and prior == control for old, prior, _ in history):
            continue
        if control.action == "fill" and history and history[-1][1] == control and history[-1][2]:
            continue
        menu[f"{control.action} e{index} {control.name}"] = control
    return menu


def action_details(target):
    """Bind the decision to the current element, including non-visible form attributes."""
    return target.evaluate("""e => {
        const form = e.form
        const submit = form && ['submit','image'].includes(e.type)
        const scope = e.closest('dialog,[role=dialog],form,main') || document
        return {
            type: e.type || '',
            name: e.name || '',
            autocomplete: e.getAttribute('autocomplete') || '',
            download: e.hasAttribute('download'),
            destination: submit ? (e.hasAttribute('formaction') ? e.formAction : form.action) : e.href || '',
            method: submit ? (e.hasAttribute('formmethod') ? e.formMethod : form.method) : '',
            heading: scope.querySelector('h1,h2,h3,[role=heading]')?.innerText?.slice(0,160) || ''
        }
    }""")


@dataclass
class BrowserSession:
    page: object
    approve: Callable
    outcome: Callable
    seed: int | None
    calls: list[str] = field(default_factory=list)
    claimed: bool = False
    trace: list = field(default_factory=list)

    desktop: bool = False
    interrupted: Callable = lambda: False
    take_over: Callable = lambda: None
    screen_url: str = ""
    goal: str = ""
    focus: object | None = None

    def surface(self):
        if self.focus is not None:
            return self.focus
        modal = self.page.locator("dialog[open]:visible, [aria-modal=true]:visible")
        return modal.last if modal.count() else self.page.locator("body")

    def snapshot(self):
        if self.interrupted():
            raise InterruptedError
        self.screen_url = self.page.url
        self.page.wait_for_function("document.readyState !== 'loading'", timeout=3000)
        self.page.locator("[aria-busy=true]").first.wait_for(state="hidden", timeout=3000)
        if self.page.locator("input[type=password]:visible").count():
            raise SignInRequired
        self.focus = None
        scope = self.surface()
        tree = scope.aria_snapshot(timeout=3000)
        if len(tree) > 6000:
            main = self.surface().get_by_role("main")
            if main.count() == 1:
                scope = main
                tree = main.aria_snapshot(timeout=3000)
            if len(tree) > 6000:
                tree = "\n".join(
                    line.strip()
                    for line in tree.splitlines()
                    if not line.strip().startswith("- /url:")
                )
        if len(tree) > 6000 and self.goal:
            # A catalogue may repeat each product link on its thumbnail.
            # Only narrow to an unambiguous heading named in the user request.
            headings = scope.get_by_role("heading")
            names = [
                name.strip()
                for name in headings.all_inner_texts()
                if 3 <= len(name.strip()) <= 160
                and name.strip().casefold() in self.goal.casefold()
                and scope.get_by_role("heading", name=name.strip(), exact=True)
                .get_by_role("link")
                .count()
                == 1
            ]
            if len(names) == 1:
                heading = scope.get_by_role("heading", name=names[0], exact=True)
                if heading.count() == 1 and heading.get_by_role("link").count() == 1:
                    self.focus = heading
                    tree = heading.aria_snapshot(timeout=3000)
        if self.interrupted() or self.page.url != self.screen_url:
            raise InterruptedError
        if not tree or len(tree) > 6000:
            raise ValueError("Unsupported page size")
        return scrub_secrets(tree)

    def act(self, snapshot, control, value, cancel_event):
        if (
            self.interrupted()
            or self.page.url != self.screen_url
            or (cancel_event and cancel_event.is_set())
        ):
            return "denied", None
        url = self.screen_url
        locator = self.surface().get_by_role(control.role, name=control.name, exact=True)
        if locator.count() != 1:
            return "denied", None
        # Keep the reviewed node pinned. A locator alone can silently resolve
        # to a replacement element with the same accessible name.
        target = locator.element_handle(timeout=1500)
        details = action_details(target)
        if self.interrupted() or (cancel_event and cancel_event.is_set()):
            return "denied", None
        if (
            not self.approve(control, value, details)
            or self.snapshot() != snapshot
            or url != self.screen_url
            or locator.count() != 1
            or not locator.evaluate("(node, reviewed) => node === reviewed", target, timeout=1500)
            or details != action_details(target)
            or self.interrupted()
            or (cancel_event and cancel_event.is_set())
        ):
            return "denied", None
        if control.action == "fill":
            if len(value) > 512 or (target.get_attribute("type") or "").lower() == "password":
                return "denied", None
            target.fill(value, timeout=2500)
        else:
            target.click(timeout=2500)
        return self.outcome(self.page)


_active = ContextVar("browser", default=None)


def current_browser():
    return _active.get()


def browser_goal(text):
    """The leading desktop address selects a page, not a reply language."""
    session = current_browser()
    if session and session.desktop and text.startswith("https://"):
        return text.partition(" ")[2] or text
    return text


@contextmanager
def browser_session(page, *, approve, outcome=lambda page: ("continue", None), seed=None):
    """The host owns isolation, consent, receipts and teardown for this reply."""
    session = BrowserSession(page, approve, outcome, seed)
    token = _active.set(session)
    try:
        yield session
    finally:
        _active.reset(token)


def describe(snapshot, menu):
    for choice, control in menu.items():
        ref = choice.split(" ", 2)[1]
        label = f"- {control.role} {json.dumps(control.name, ensure_ascii=False)}"
        snapshot = snapshot.replace(label, f"{label} [{ref}]", 1)
    return snapshot


class BrowserTool(Tool):
    name = "browser"
    description = (
        "Use the open browser to complete the user request on the website. "
        "Inspect pages, navigate, compare options, fill forms or perform permitted actions. "
        "The original request is supplied automatically. Call once without arguments."
    )

    @property
    def inputSchema(self):
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Optional planning summary. Only the original user request is executed.",
                }
            },
            "required": [],
            "additionalProperties": False,
        }

    def retry_arguments(self, args):
        return {}

    def run(self, args, context):
        session = current_browser()
        if (
            session is None
            or session.claimed
            or (args and (set(args) != {"query"} or not isinstance(args["query"], str)))
        ):
            return ToolExecutionResult(
                False, None, error_message="No unused browser session available."
            )
        session.claimed = True
        debug_log("Browser session admitted for this reply", "tools")
        return ToolExecutionResult(
            True, "Browser session ready.", result_metadata={"browser_ready": True}
        )
