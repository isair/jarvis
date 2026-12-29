"""One explicitly supplied Playwright page, with host approval before each action."""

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


@dataclass
class BrowserSession:
    page: object
    approve: Callable
    outcome: Callable
    seed: int | None
    calls: list[str] = field(default_factory=list)
    claimed: bool = False
    trace: list = field(default_factory=list)

    def surface(self):
        modal = self.page.locator("dialog[open]:visible, [aria-modal=true]:visible")
        return modal.last if modal.count() else self.page.locator("body")

    def snapshot(self):
        self.page.locator("[aria-busy=true]").first.wait_for(state="hidden", timeout=3000)
        if self.page.locator("input[type=password]:visible").count():
            raise SignInRequired
        tree = self.surface().aria_snapshot(timeout=3000)
        if not tree or len(tree) > 6000:
            raise ValueError("Unsupported page size")
        return scrub_secrets(tree)

    def act(self, snapshot, control, value, cancel_event):
        if cancel_event and cancel_event.is_set():
            return "denied", None
        if not self.approve(control, value) or self.snapshot() != snapshot:
            return "denied", None
        locator = self.surface().get_by_role(control.role, name=control.name, exact=True)
        if locator.count() != 1 or (cancel_event and cancel_event.is_set()):
            return "denied", None
        if control.action == "fill":
            if len(value) > 512 or locator.get_attribute("type", timeout=1500) == "password":
                return "denied", None
            locator.fill(value, timeout=2500)
        else:
            locator.click(timeout=2500)
        return self.outcome(self.page)


_active = ContextVar("browser", default=None)


def current_browser():
    return _active.get()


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
