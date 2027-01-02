"""Foreground Chromium lifecycle. The desktop owns a private control directory."""

import json
import os
import re
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from uuid import uuid4

from .browser_transport import browser_proxy
from .debug import debug_log
from .llm import Tier, get_llm_backend, http, resolve_model
from .tools.builtin.browser import (
    PageConnectionError,
    SiteAccessDenied,
    browser_session,
    current_browser,
    navigate_read,
)
from .tools.public_http import _page_target, _public_addresses
from .utils.redact import scrub_secrets


class SiteUnavailable(Exception):
    """The user requested a website but no suitable public result was available."""


def _local_models(cfg):
    return http.is_local_endpoint(get_llm_backend(cfg).base_url) and all(
        model and not model.lower().endswith((":cloud", "-cloud"))
        for model in (resolve_model(cfg, Tier.CHAT), resolve_model(cfg, Tier.FAST))
    )


@http.local_only()
def requested_url(cfg, text, source, stopped=lambda: False):
    if source not in ("chat", "voice") or getattr(cfg, "browser_enabled", False) is not True:
        return None
    addresses = re.findall(r'https://[^\s<>"\u201d]+', text)
    if len(addresses) > 1:
        return None
    if addresses and text.lstrip().startswith(addresses[0]):
        return addresses[0]
    if not addresses and not cfg.web_search_enabled:
        return None
    if not _local_models(cfg):
        return None
    from .reply.browser_discovery import find_site, site_request

    try:
        query = site_request(cfg, text)
    except Exception as exc:  # noqa: BLE001 - leave ordinary routing available
        debug_log(f"Browser routing unavailable ({type(exc).__name__})", "planning")
        return None
    if stopped():
        raise InterruptedError
    if query is None:
        return None
    if addresses:
        return addresses[0].rstrip(".,!?")
    if query:
        try:
            url = find_site(cfg, query, text, stopped)
            if url:
                return url
        except Exception as exc:  # noqa: BLE001 - never navigate to a guessed address
            debug_log(f"Browser search unavailable ({type(exc).__name__})", "tools")
    raise SiteUnavailable


def public_https(url):
    try:
        target = urlsplit(url)
        if target.scheme != "https" or target.username is not None or "\\" in url:
            return False
        host, port = _page_target(url)
        try:
            _public_addresses(host, port)
        except socket.gaierror as exc:
            if exc.errno != socket.EAI_AGAIN:
                raise
            debug_log("Rechecking public addresses after temporary DNS failure", "tools")
            _public_addresses(host, port)
        return True
    except (ValueError, OSError):
        return False


class Panel:
    """Atomic requests with fresh capabilities. Responses carry no page data."""

    def __init__(self, folder, cancel, active=None):
        self.folder = folder
        self.cancel = cancel
        self.active = active

    @property
    def stopped(self):
        return bool(
            (self.cancel and self.cancel.is_set())
            or (self.active and not self.active())
            or not self.folder.is_dir()
            or (self.folder / "stop").exists()
        )

    @property
    def manual(self):
        return (self.folder / "manual").exists()

    def show(self, mode, detail=""):
        self.token = uuid4().hex
        temp = self.folder / "pending"
        temp.write_text(json.dumps([self.token, mode, detail]), encoding="utf-8")
        temp.replace(self.folder / "request")

    def offer_takeover(self, pump):
        if self.manual or self.stopped:
            return
        self.show("blocked")
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline and not self.stopped and not self.manual:
            pump()

    def ask(self, detail, pump):
        if self.manual or self.stopped:
            return False
        self.show("confirm", detail)
        deadline = time.monotonic() + 90
        try:
            while time.monotonic() < deadline and not self.stopped and not self.manual:
                if (self.folder / (self.token + ".allow")).exists():
                    return True
                pump()
            return False
        finally:
            if not self.stopped and not self.manual:
                self.show("working")


def profile_path():
    return Path.home() / ".jarvis-chromium"


def ensure_chromium(executable, panel, pump):
    """Use the same Playwright distribution and cache as the desktop runtime."""
    if Path(executable).is_file():
        return
    if not panel.ask(
        "Download and install Playwright Chromium for Jarvis? This contacts the Playwright download service.",
        pump,
    ):
        raise InterruptedError
    from playwright._impl._driver import compute_driver_executable, get_driver_env

    panel.show("install")
    debug_log("Installing Chromium with user permission", "tools")
    with subprocess.Popen(
        [*compute_driver_executable(), "install", "chromium", "--no-shell"],
        env={**get_driver_env(), "PLAYWRIGHT_SKIP_BROWSER_GC": "1"},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as process:
        deadline = time.monotonic() + 300
        while process.poll() is None:
            if panel.stopped or time.monotonic() >= deadline:
                process.kill()
                raise InterruptedError
            time.sleep(0.2)
        if process.returncode or not Path(executable).is_file():
            raise RuntimeError("Chromium installation failed")


DOCUMENT_READY_SECONDS = 60
_REFUSALS = {401, 403, 429}


class PageOpenTimeout(TimeoutError):
    """The initial navigation or document took too long."""


def _open_page(page, url, interrupted):
    from playwright.sync_api import Error
    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    if interrupted():
        raise InterruptedError
    deadline = time.monotonic() + DOCUMENT_READY_SECONDS
    # A slow parser must never trigger another request.
    try:
        response = navigate_read(
            page, url, lambda: page.goto(url, wait_until="commit", timeout=20000), interrupted
        )
    except PlaywrightTimeout as exc:
        raise PageOpenTimeout("navigation") from exc
    except Error as exc:
        raise PageConnectionError from exc
    if response and response.status in _REFUSALS:
        raise SiteAccessDenied(response.status)

    committed = page.url
    while True:
        if interrupted() or page.url != committed:
            raise InterruptedError
        remaining = int((deadline - time.monotonic()) * 1000)
        if remaining < 1:
            raise PageOpenTimeout("document parsing")
        try:
            page.wait_for_load_state("domcontentloaded", timeout=min(500, remaining))
        except PlaywrightTimeout:
            continue
        if interrupted() or page.url != committed:
            raise InterruptedError
        return


_LINUX_CHROME = Path("/opt/google/chrome/chrome")


def launch_browser(browser, profile, panel, proxy):
    """Keep the sandbox mandatory even when Linux restricts user namespaces."""
    from playwright.sync_api import Error

    options = dict(
        proxy=proxy,
        args=["--disable-quic", "--force-webrtc-ip-handling-policy=disable_non_proxied_udp"],
        headless=False,
        chromium_sandbox=True,
        accept_downloads=False,
        service_workers="block",
        no_viewport=True,
    )
    try:
        return browser.launch_persistent_context(profile, **options)
    except Error as exc:
        if sys.platform != "linux" or not any(
            marker in str(exc) for marker in ("Chromium sandboxing failed!", "No usable sandbox!")
        ):
            raise
        debug_log("Linux blocked the Chromium sandbox", "tools")
        if not _LINUX_CHROME.is_file():
            raise

    if not panel.ask(
        "Linux blocked Chromium’s sandbox. Use the installed Google Chrome for this request "
        "with sandboxing and a separate Jarvis profile?",
        lambda: time.sleep(0.1),
    ) or panel.stopped or panel.manual:
        raise InterruptedError
    separate = profile.with_name(profile.name + "-system")
    if separate.is_symlink():
        raise ValueError("Invalid browser profile")
    separate.mkdir(mode=0o700, exist_ok=True)
    debug_log("Opening approved sandboxed system Chrome with a separate profile", "tools")
    return browser.launch_persistent_context(separate, executable_path=_LINUX_CHROME, **options)


@contextmanager
def visible_page(panel):
    from playwright.sync_api import sync_playwright

    profile = profile_path()
    if profile.is_symlink():
        raise ValueError("Invalid browser profile")
    profile.mkdir(mode=0o700, exist_ok=True)
    if getattr(sys, "frozen", False):
        os.environ.setdefault(
            "PLAYWRIGHT_BROWSERS_PATH", str(Path.home() / ".cache" / "jarvis-playwright")
        )
    with sync_playwright() as pw, browser_proxy() as proxy:
        ensure_chromium(pw.chromium.executable_path, panel, lambda: time.sleep(0.1))
        if panel.stopped:
            raise InterruptedError
        panel.show("working")
        context = launch_browser(pw.chromium, profile, panel, proxy)
        try:
            page = context.pages[0] if context.pages else context.new_page()
            for other in context.pages[1:]:
                other.close()
            context.route(
                "**/*",
                lambda route: (
                    route.continue_() if public_https(route.request.url) else route.abort()
                ),
            )
            context.route_web_socket("**/*", lambda socket: socket.close())
            context.on("page", lambda popup: popup.close())
            yield page
        finally:
            context.close()


@contextmanager
def desktop_session(cfg, url, cancel, active):
    if not _local_models(cfg):
        raise ValueError("Local model required")
    if not public_https(url):
        raise ValueError("Public HTTPS required")
    with TemporaryDirectory(dir=os.environ["JARVIS_BROWSER_CONTROLS"]) as directory:
        panel = Panel(Path(directory), cancel, active)
        with visible_page(panel) as page:

            def pump():
                from playwright.sync_api import Error

                try:
                    page.wait_for_timeout(100)
                except Error:
                    if not page.is_closed():
                        raise
                    (panel.folder / "stop").touch()

            def approve(control, value, target):
                from .reply.browser import routine_action

                if scrub_secrets(value) == value and routine_action(cfg, session, control, target):
                    debug_log("Routine browser action permitted", "tools")
                    return True
                if session.interrupted():
                    return False
                details = {"Page": session.screen_url, control.action.capitalize(): control.name}
                if target["heading"]:
                    details["Context"] = target["heading"]
                if control.action == "fill":
                    details["Value"] = value
                elif target["destination"]:
                    details["Destination"] = target["destination"]
                allowed = panel.ask(details, pump)
                debug_log(
                    "Browser action authorised once" if allowed else "Browser action declined",
                    "tools",
                )
                return allowed

            refusal = None

            def observe(response):
                nonlocal refusal
                if (
                    response.status in _REFUSALS
                    and response.request.is_navigation_request()
                    and response.frame == page.main_frame
                ):
                    refusal = response.status
                    debug_log(f"Browser stopped on HTTP {refusal}", "tools")

            page.on("response", observe)

            def interrupted():
                if panel.manual or panel.stopped or page.is_closed():
                    return True
                if refusal:
                    raise SiteAccessDenied(refusal)
                return False

            try:
                _open_page(page, url, interrupted)
                debug_log("Opened dedicated Chromium profile", "tools")
                with browser_session(page, approve=approve) as session:
                    session.desktop = True
                    session.interrupted = interrupted
                    session.take_over = lambda: (panel.folder / "manual").touch()
                    yield session
            finally:
                page.remove_listener("response", observe)
                if refusal and not page.is_closed():
                    panel.offer_takeover(pump)
                if panel.manual and not panel.stopped and not page.is_closed():
                    debug_log("Chromium control transferred to user", "tools")
                    panel.show("manual")
                    deadline = time.monotonic() + 900
                    while (
                        not panel.stopped and not page.is_closed() and time.monotonic() < deadline
                    ):
                        pump()


def with_desktop_browser(run):
    @wraps(run)
    def foreground(db, cfg, tts, text, dialogue_memory, *args, **kwargs):
        from .reply.document_navigation import request as document_request

        if (
            current_browser() is not None
            or document_request(cfg, text, kwargs.get("desktop_source")) is not None
            or getattr(cfg, "browser_enabled", False) is not True
            or kwargs.get("desktop_source") not in ("chat", "voice")
        ):
            return run(db, cfg, tts, text, dialogue_memory, *args, **kwargs)
        cancel = kwargs.get("cancel_event")
        active = kwargs.get("desktop_active")

        def stopped():
            return (cancel and cancel.is_set()) or (active and not active())

        if stopped():
            return None
        try:
            url = requested_url(cfg, text, kwargs.get("desktop_source"), stopped)
        except InterruptedError:
            return None
        except SiteUnavailable:
            return (
                None
                if stopped()
                else "I couldn't verify the right website. Could you share the link?"
            )
        if stopped():
            return None
        with ExitStack() as stack:
            if url:
                stack.enter_context(http.local_only())
                try:
                    stack.enter_context(desktop_session(cfg, url, cancel, active))
                except PageOpenTimeout as exc:
                    debug_log(f"Browser opening timed out during {exc}", "tools")
                    return (
                        None
                        if stopped()
                        else "The website took too long to load. I couldn't read the page."
                    )
                except (SiteAccessDenied, PageConnectionError) as exc:
                    return None if stopped() else str(exc)
                except InterruptedError:
                    return None if cancel and cancel.is_set() else "Browser request cancelled."
                except Exception as exc:  # noqa: BLE001 - never fall back to another tool on launch failure
                    debug_log(f"Chromium unavailable ({type(exc).__name__})", "tools")
                    return "Could not open Chromium. Check the desktop app, local model, public HTTPS address and Playwright Chromium installation."
            return run(db, cfg, tts, text, dialogue_memory, *args, **kwargs)

    return foreground
