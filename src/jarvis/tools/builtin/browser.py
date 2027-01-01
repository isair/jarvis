"""One explicitly supplied Playwright page, with host policy checks before each action."""

import hashlib
import itertools
import json
import re
import time
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlsplit

from ...debug import debug_log
from ...utils.redact import scrub_secrets
from ..base import Tool
from ..types import ToolExecutionResult

DESKTOP_SNAPSHOT_SECONDS = 60


class SnapshotTimeout(TimeoutError):
    def __init__(self, stage):
        self.stage = stage
        debug_log(f"Browser snapshot timed out during {stage}", "tools")
        super().__init__(stage)


def _remaining_ms(deadline, stage):
    remaining = int((deadline - time.monotonic()) * 1000)
    if remaining < 1:
        # Playwright treats zero as an unlimited wait.
        raise SnapshotTimeout(stage)
    return remaining


def _read_tree(locator, deadline, stage, timeout=3000):
    if deadline is None:
        return locator.aria_snapshot(timeout=timeout)
    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    try:
        return locator.aria_snapshot(timeout=_remaining_ms(deadline, stage))
    except PlaywrightTimeout as exc:
        raise SnapshotTimeout(stage) from exc


class PageConnectionError(RuntimeError):
    """A failed document load cannot provide evidence."""

    def __init__(self):
        super().__init__(
            "I couldn't connect to the page. Check the connection or share another public link."
        )


class SiteAccessDenied(Exception):
    """Never expose a refused document as evidence."""

    def __init__(self, status):
        super().__init__(
            f"The website blocked access (HTTP {status}). I couldn't read it. "
            "Please share another public link from that site or paste the relevant text."
        )


def navigate_read(page, url, navigate, interrupted):
    """Reconnect a single unsent GET without replaying the originating action."""
    from playwright.sync_api import Error
    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    target = urlsplit(url)
    if (
        target.scheme != "https"
        or target.username is not None
        or target.query
        or target.fragment
        or scrub_secrets(url) != url
    ):
        return navigate()

    requests = []

    def observe(request):
        if request.is_navigation_request() and request.frame == page.main_frame:
            requests.append(request)

    def unsent():
        return (
            len(requests) == 1
            and requests[0].method == "GET"
            and requests[0].url == url
            and requests[0].redirected_from is None
            and requests[0].failure
            in {
                "net::ERR_NAME_NOT_RESOLVED",
                "net::ERR_CONNECTION_REFUSED",
                "net::ERR_INTERNET_DISCONNECTED",
                "net::ERR_ADDRESS_UNREACHABLE",
            }
            and requests[0].response() is None
        )

    page.on("request", observe)
    try:
        try:
            response = navigate()
        except PlaywrightTimeout:
            raise
        except Error:
            if not unsent():
                raise
        else:
            if not unsent():
                return response
        if interrupted():
            raise InterruptedError
        # The failed navigation event can precede Chromium's error document.
        page.wait_for_timeout(350)
        if interrupted() or page.url != "chrome-error://chromewebdata/" or not unsent():
            raise InterruptedError
    finally:
        page.remove_listener("request", observe)

    if interrupted():
        raise InterruptedError
    debug_log("Reconnecting an unsent browser read once", "tools")
    return page.goto(url, wait_until="commit", timeout=20000)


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


def _control(line):
    match = re.match(r'^\s*- (button|textbox|link) ("(?:[^"\\]|\\.)+")(.*)$', line)
    if not match or "[disabled]" in match[3]:
        return None
    try:
        name = json.loads(match[2])
    except ValueError:
        return None
    if len(name) <= 160:
        return Control(match[1], name)
    return None


def controls(snapshot, history):
    """Resolve only unambiguous, enabled controls on the current screen."""
    found = filter(None, map(_control, snapshot.splitlines()))
    menu = {}
    for index, (control, count) in enumerate(Counter(found).items(), 1):
        if count != 1 or any(old == snapshot and prior == control for old, prior, _ in history):
            continue
        if control.action == "fill" and history and history[-1][1] == control and history[-1][2]:
            continue
        menu[f"{control.action} e{index} {control.name}"] = control
    return menu


def _reading_excerpt(tree, goal, *, limit=6000, sections=()):
    """Rank visible text by rare goal words and preserve document order."""
    terms = set(re.findall(r"\w+", goal.casefold()))
    links = set(controls(tree, []).values())
    frequency = Counter(re.findall(r"\w+", tree.casefold()))
    ranked = []
    for index, line in enumerate(tree.splitlines()):
        if line.startswith("- link ") and _control(line) not in links:
            continue
        if not line.startswith(
            ("- heading ", "- paragraph:", "- text:", "- row ", "- link ", "- cell ", "- listitem:")
        ):
            continue
        # Long prose can span the entire budget. Mark every fragment as
        # inert text so a split cannot turn a quoted label into a control.
        for offset in range(0, len(line), 1500):
            part = line[offset : offset + 1500]
            words = set(re.findall(r"\w+", part.casefold()))
            score = sum(len(w) / frequency[w] for w in sorted(terms & words) if frequency[w])
            if line in sections:
                score += 50
            if len(line) > 1500:
                part = f"- text: …{part}…"
            ranked.append((-score, (index, offset), part))

    remaining = limit
    selected = []
    for _, index, line in sorted(ranked):
        if len(line) + 1 <= remaining:
            selected.append((index, line))
            remaining -= len(line) + 1
    return "\n".join(line for _, line in sorted(selected))


def named_versions(goal):
    return list(dict.fromkeys(re.findall(r"(?<![\w.])\d+(?:\.\d+){2,}(?!\w|\.\d)", goal)))


def _comparison_headings(scope, goal, deadline):
    """Read a bounded set of plain headings for explicitly named versions."""
    versions = named_versions(goal)
    if not 2 <= len(versions) <= 5:
        return ""
    lines = []
    for version in sorted(versions):
        pattern = re.compile(r"(?<![\w.])" + re.escape(version) + r"(?!\w|\.\d)")
        headings = scope.get_by_role("heading", name=pattern)
        if headings.count() != 1:
            return ""
        line = _read_tree(headings, deadline, "headings", 1500)
        if (
            len(line) > 300
            or not re.fullmatch(r'- heading "[^"\n]+" \[level=\d+\]', line)
            or not pattern.search(line)
        ):
            return ""
        lines.append(line)
    return "\n".join(lines)


def _link_hints(tree, url, visited):
    """Filter hints only. The actual node and destination still require approval."""
    excluded = set()
    local = set()
    previous = urlsplit(url)
    branch = previous.path.rpartition("/")[0] + "/"
    lines = tree.splitlines()
    for line, following in itertools.pairwise(lines):
        path = following.strip()
        if not path.startswith("- /url: "):
            continue
        control = _control(line)
        if not control or control.role != "link":
            continue
        try:
            target = urlsplit(urljoin(url, path[8:].strip('"')))
            if (
                target.scheme != "https"
                or target.netloc != previous.netloc
                or scrub_secrets(target.geturl()) != target.geturl()
                or target._replace(fragment="").geturl() in visited
            ):
                excluded.add(control.name)
            elif branch != "/" and target.path.startswith(branch):
                local.add(control.name)
        except ValueError:
            excluded.add(control.name)
    return excluded, local - excluded


def _card_groups(tree):
    """Keep descriptions for neighbouring cards with the same destination directory."""
    groups = {}
    for label, path, description in re.findall(
        r"(?m)^ *- heading [^\n]+:\n +(- link [^\n]+)\n +- /url: (/[^\n]+)\n +- text: ([^\n]+)",
        tree,
    ):
        control = _control(label)
        if control and path.count("/") >= 2:
            group = groups.setdefault(path.rsplit("/", 1)[0], {})
            group[control.name] = scrub_secrets(description[:180])
    return max((g for g in groups.values() if 4 <= len(g) <= 12), key=len, default={})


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


def _matches_panel(target, panel, expanded):
    return panel.is_visible() == expanded and target.evaluate(
        """(e,args) => {
        const [p,open]=args
        return e.matches('button[type="button"]:enabled') && !e.form && !e.closest('a,form')
            && e.getAttribute('aria-expanded')===String(open)
            && p.isConnected && p.id && e.getAttribute('aria-controls')===p.id
            && document.getElementById(p.id)===p
    }""",
        [panel, expanded],
    )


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
    full_screen: bytes | None = None
    visited: set[str] = field(default_factory=set)
    excluded_links: set[str] = field(default_factory=set)
    branch_links: set[str] = field(default_factory=set)
    sections: list[str] = field(default_factory=list)
    cards: dict[str, str] = field(default_factory=dict)
    captions: list[str] = field(default_factory=list)
    version_section: object | None = None

    def check_active(self):
        if self.interrupted():
            raise InterruptedError

    def title(self):
        self.check_active()
        return self.page.title()

    def surface(self):
        self.check_active()
        if self.focus is not None:
            return self.focus
        modal = self.page.locator("dialog[open]:visible, [aria-modal=true]:visible")
        return modal.last if modal.count() else self.page.locator("body")

    def _named_section(self, scope, heading):
        """Only focus a homepage section if every copy has one safe destination."""
        if len(heading) > 6000:
            return False
        exact = [
            c
            for c in controls(heading, []).values()
            if c.role == "link"
            and len(c.name) >= 4
            and c.name.casefold() in self.goal.casefold()
            and c.name not in self.excluded_links
        ]
        if len(exact) != 1:
            return False
        self.check_active()
        links = scope.get_by_role("link", name=exact[0].name, exact=True)
        destinations = links.evaluate_all("""nodes => nodes.map(n =>
            n.hasAttribute('download') ? '' : n.href)""")
        if len(set(destinations)) != 1 or not destinations[0]:
            return False
        target = urlsplit(destinations[0])
        # Exclude home links and filenames such as a site's index document.
        return (
            target.scheme == "https"
            and target.netloc == urlsplit(self.screen_url).netloc
            and not target.fragment
            and not target.query
            and not target.username
            and scrub_secrets(target.geturl()) == target.geturl()
            and re.fullmatch(r"/[\w-]+/?", target.path) is not None
        )

    def _version_menu(self, scope, tree):
        """Scope a compact release section without picking a duplicate by position."""
        blocks = re.split(r"(?m)(?=^- heading )", tree)
        matches = [
            block
            for block in blocks
            if block.startswith("- heading ")
            and re.search(r'(?m)^- link "[^"\n]*\d+\.\d+\.\d+', block)
        ]
        if len(matches) != 1 or len(matches[0]) > 1500:
            return ""
        block = matches[0].strip()
        heading = re.match(r'^- heading "([^"]+)"', block)
        links = list(controls(block, []).values())
        if not heading or not 2 <= len(links) <= 8 or any(c.role != "link" for c in links):
            return ""
        title = scope.get_by_role("heading", name=heading[1], exact=True)
        if title.count() != 1:
            return ""
        siblings = title.locator("xpath=following-sibling::a")
        for c in links:
            self.check_active()
            copies = scope.get_by_role("link", name=c.name, exact=True)
            if copies.and_(siblings).count() != 1:
                return ""
            targets = copies.evaluate_all("els=>els.map(e=>e.hasAttribute('download')?'':e.href)")
            if len(set(targets)) != 1 or not targets[0]:
                return ""
        self.version_section = siblings
        return block

    def _wait_for_ready_page(self):
        deadline = time.monotonic() + DESKTOP_SNAPSHOT_SECONDS
        limit = deadline + DESKTOP_SNAPSHOT_SECONDS

        def progress(request):
            nonlocal deadline
            if request.resource_type in {"document", "stylesheet", "script"}:
                now = time.monotonic()
                if now < deadline:
                    deadline = min(limit, now + DESKTOP_SNAPSHOT_SECONDS)

        # Progress can buy time, never readiness. Ignore background fetches and media.
        self.page.on("requestfinished", progress)
        try:
            self._wait_for_document(lambda: deadline)
        finally:
            self.page.remove_listener("requestfinished", progress)
        return deadline

    def _wait_for_document(self, deadline):
        from playwright.sync_api import TimeoutError as PlaywrightTimeout

        # Slice only read-only waits so takeover can interrupt a stalled page.
        busy = self.page.locator("[aria-busy=true]:visible").first
        while True:
            if self.interrupted() or self.page.url != self.screen_url:
                raise InterruptedError
            stage = "document and styles"
            try:
                self.page.wait_for_function(
                    """() => {
                        if (document.readyState === 'loading') return false
                        if (document.readyState === 'complete') return true
                        for (const link of document.querySelectorAll('link[rel~="stylesheet"]')) {
                            if (link.disabled) continue
                            if (!link.sheet) return false
                            // A parent sheet exists before its imports finish loading.
                            // Opaque sheets expose no rules, so use document completion.
                            try {
                                for (const rule of link.sheet.cssRules) {
                                    if (rule.type === CSSRule.IMPORT_RULE) return false
                                    if (rule.type === CSSRule.STYLE_RULE) break
                                }
                            } catch { return false }
                        }
                        return true
                    }""",
                    polling=100,
                    timeout=min(500, _remaining_ms(deadline(), stage)),
                ).dispose()
                self.check_active()
                stage = "busy regions"
                busy.wait_for(state="hidden", timeout=min(500, _remaining_ms(deadline(), stage)))
                return
            except PlaywrightTimeout:
                _remaining_ms(deadline(), stage)

    def snapshot(self):
        if self.interrupted():
            raise InterruptedError
        self.screen_url = self.page.url
        if self.desktop and self.screen_url.startswith("chrome-error:"):
            raise PageConnectionError
        if self.desktop:
            deadline = self._wait_for_ready_page()
        else:
            deadline = None
            self.page.wait_for_function("document.readyState !== 'loading'", timeout=3000)
            self.page.locator("[aria-busy=true]").first.wait_for(state="hidden", timeout=3000)
        self.check_active()
        if self.page.locator("input[type=password]:visible").count():
            raise SignInRequired
        self.focus = None
        scope = self.surface()
        self.check_active()
        tree = _read_tree(scope, deadline, "scope")
        self.check_active()
        self.full_screen = None
        if len(tree) > 500_000:
            tree = _comparison_headings(scope, self.goal, deadline)
            if not tree:
                raise ValueError("Unsupported page size")
            debug_log("Browser reading named version headings only", "tools")
        if self.desktop:
            self.visited.add(urlsplit(self.screen_url)._replace(fragment="").geturl())
            self.excluded_links, self.branch_links = _link_hints(
                tree, self.screen_url, self.visited
            )
        self.version_section = None
        if self.desktop and len(tree) <= 6000 and len(named_versions(self.goal)) == 2:
            block = self._version_menu(scope, tree)
            if block:
                debug_log("Browser scoped a version menu", "tools")
                self.full_screen = hashlib.sha256(tree.encode()).digest()
                tree = block
        self.sections.clear()
        self.cards.clear()
        self.captions.clear()
        sections = set()
        if len(tree) > 6000:
            # Bind approval to omitted content as well as the visible excerpt.
            self.full_screen = hashlib.sha256(tree.encode()).digest()
            if self.desktop and self.goal and not urlsplit(self.screen_url).path.strip("/"):
                banner = scope.get_by_role("banner")
                if banner.count() > 1:
                    banner = banner.filter(has=self.page.get_by_role("heading", level=1))
                if banner.count() == 1:
                    heading = _read_tree(banner, deadline, "banner", 1500)
                    if self._named_section(scope, heading):
                        self.focus = banner
                        tree = heading
            self.check_active()
            main = scope.get_by_role("main")
            if self.focus is None and main.count() == 1:
                scope = main
                self.check_active()
                content = _read_tree(main, deadline, "main")
                if self.desktop and self.goal:
                    # Preserve short navigation labels only if unique across the whole page.
                    unique = set(controls(tree, []).values())
                    inside = set(map(_control, content.splitlines()))
                    terms = set(re.findall(r"\w{4,}", self.goal.casefold()))
                    extra = [
                        line.strip()
                        for line in tree.splitlines()
                        if (item := _control(line))
                        and item.role == "link"
                        and item in unique
                        and item not in inside
                        and len(item.name) <= 36
                        and (
                            len(content) > 6000
                            or terms.intersection(re.findall(r"\w+", item.name.casefold()))
                        )
                    ][:48]
                    lines = [
                        line
                        for line in content.splitlines()
                        if not (item := _control(line)) or item in unique
                    ]
                    content = "\n".join(lines + extra)
                tree = content
            if len(tree) > 6000:
                if self.desktop:
                    # Retain section menus and cards even when their labels use synonyms.
                    for block in re.finditer(
                        r"(?m)^( *)- navigation[^\n]*\n((?:\1  [^\n]*\n)+)", tree
                    ):
                        labels = [
                            x.strip()
                            for x in block[2].splitlines()
                            if x.strip().startswith("- link ")
                        ]
                        sections.update(labels)
                        if not self.sections and 2 <= len(labels) <= 12:
                            self.sections = [c.name for line in labels if (c := _control(line))]
                    # Leave space for short, distinct index labels amid long lists of news.
                    sections.update(re.findall(r'(?m)^ *(- link "[^"\d\n]{3,32}":?)$', tree)[:64])
                    self.cards = _card_groups(tree)
                    # A caption can be omitted by the excerpt while its full link survives.
                    self.captions = re.findall(
                        r"(?m)^ *- img [^\n]+\n +- text: ([^\n]{3,48})$", scrub_secrets(tree)
                    )[:48]
                    sections.update(
                        re.findall(r"(?m)^ *- heading [^\n]+:\n +(- link [^\n]+)", tree)
                    )
                tree = "\n".join(
                    line.strip()
                    for line in tree.splitlines()
                    if not line.strip().startswith("- /url:")
                )
        if len(tree) > 6000 and self.goal:
            # A catalogue may repeat each product link on its thumbnail.
            # Only narrow to an unambiguous heading named in the user request.
            self.check_active()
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
            self.check_active()
            if len(names) == 1:
                heading = scope.get_by_role("heading", name=names[0], exact=True)
                if heading.count() == 1 and heading.get_by_role("link").count() == 1:
                    self.focus = heading
                    tree = _read_tree(heading, deadline, "heading")
            if len(tree) > 6000:
                tree = _reading_excerpt(scrub_secrets(tree), self.goal, sections=sections)
                debug_log("Browser using a bounded page excerpt", "tools")
        if self.interrupted() or self.page.url != self.screen_url:
            raise InterruptedError
        if not tree or len(tree) > 6000:
            raise ValueError("Unsupported page size")
        return scrub_secrets(tree)

    def collapsed_sections(self, menu):
        """Only visible named buttons are candidates. Never read a closed panel."""
        labels = (
            self.surface()
            .locator('button[type="button"][aria-expanded="false"][aria-controls]:visible')
            .evaluate_all(
                """nodes => nodes.filter(e=>!e.form && !e.disabled && !e.closest('a,form'))
            .map(e=>e.getAttribute('aria-label') || e.innerText.trim())"""
            )
        )
        return {c.name: k for k, c in menu.items() if c.role == "button" and c.name in labels}

    def _ready_for_action(self, target, control, cancelled):
        """Wait without dispatch, then recheck the reviewed page and pinned node."""
        from playwright.sync_api import TimeoutError as PlaywrightTimeout

        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline and not cancelled():
            try:
                if control.action == "fill":
                    target.wait_for_element_state("editable", timeout=250)
                else:
                    target.click(trial=True, timeout=250)
                return not cancelled()
            except PlaywrightTimeout:
                continue
        return False

    def act(
        self,
        snapshot,
        control,
        value,
        cancel_event,
        *,
        reading=False,
        return_url="",
        disclosure=False,
    ):
        if (
            self.interrupted()
            or self.page.url != self.screen_url
            or (cancel_event and cancel_event.is_set())
        ):
            return "denied", None
        url = self.screen_url
        full_screen = self.full_screen
        locator = self.surface().get_by_role(control.role, name=control.name, exact=True)
        if self.version_section is not None:
            if not reading or control.role != "link":
                return "denied", None
            locator = locator.and_(self.version_section)
        if locator.count() != 1:
            return "denied", None
        # Keep the reviewed node pinned. A locator alone can silently resolve
        # to a replacement element with the same accessible name.
        target = locator.element_handle(timeout=1500)
        details = action_details(target)
        panel = None
        if disclosure:
            if (
                not self.desktop
                or control.role != "button"
                or value
                or reading
                or return_url
                or details["destination"]
                or details["download"]
            ):
                return "denied", None
            panel = target.evaluate_handle("""e => {
                const id=e.getAttribute('aria-controls')
                if (!id || /\\s/.test(id) || document.querySelectorAll('#'+CSS.escape(id)).length!==1) return null
                return document.getElementById(id)
            }""").as_element()
            if not panel or not _matches_panel(target, panel, False):
                return "denied", None
        if return_url and (
            reading or details["destination"] != return_url or return_url not in self.visited
        ):
            return "denied", None
        if reading or return_url:
            destination = urlsplit(details["destination"])
            if (
                control.role != "link"
                or details["download"]
                or destination.scheme != "https"
                or destination.netloc != urlsplit(url).netloc
                or destination.username is not None
                or scrub_secrets(details["destination"]) != details["destination"]
                or details["destination"] == url
                or (not return_url and destination._replace(fragment="").geturl() in self.visited)
            ):
                return "denied", None

        def cancelled():
            return self.interrupted() or (cancel_event and cancel_event.is_set())

        if (
            cancelled()
            or not self.approve(control, value, details)
            or cancelled()
            or (self.desktop and not self._ready_for_action(target, control, cancelled))
            or self.snapshot() != snapshot
            or full_screen != self.full_screen
            or url != self.screen_url
            or locator.count() != 1
            or not locator.evaluate("(node, reviewed) => node === reviewed", target, timeout=1500)
            or details != action_details(target)
            or (disclosure and not _matches_panel(target, panel, False))
            or cancelled()
        ):
            return "denied", None
        if control.action == "fill":
            if (len(value) > 512 or (target.get_attribute("type") or "").lower() == "password"
                    or cancelled()):
                return "denied", None
            target.fill(value, timeout=2500)
        elif self.desktop and reading:
            navigate_read(
                self.page,
                details["destination"],
                lambda: target.click(timeout=20000),
                cancelled,
            )
        else:
            target.click(timeout=20000 if control.role == "link" else 2500)
        if cancelled():
            raise InterruptedError
        if disclosure:
            if target.get_attribute("aria-expanded") == "true":
                panel.wait_for_element_state("visible", timeout=1500)
            self.check_active()
            if self.page.url != url or not _matches_panel(target, panel, True):
                debug_log("Browser could not verify an expanded section", "tools")
                return "denied", None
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
