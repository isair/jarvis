"""Foreground Chromium lifecycle. The desktop owns a private control directory."""

import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from uuid import uuid4

from .debug import debug_log
from .llm import get_llm_backend
from .tools.builtin.browser import browser_session, current_browser
from .tools.public_http import _is_public_url
from .utils.redact import scrub_secrets


def requested_url(cfg, text, source):
    if source not in ("chat", "voice") or getattr(cfg, "browser_enabled", False) is not True:
        return None
    words = text.split()
    if words and words[0].startswith("https://") and text.lower().count("https://") == 1:
        return words[0]
    return None


def public_https(url):
    try:
        target = urlsplit(url)
        return (
            target.scheme == "https"
            and target.username is None
            and "\\" not in url
            and _is_public_url(url)
        )
    except ValueError:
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


@contextmanager
def visible_page(panel, url):
    from playwright.sync_api import sync_playwright

    profile = profile_path()
    if profile.is_symlink():
        raise ValueError("Invalid browser profile")
    profile.mkdir(mode=0o700, exist_ok=True)
    if getattr(sys, "frozen", False):
        os.environ.setdefault(
            "PLAYWRIGHT_BROWSERS_PATH", str(Path.home() / ".cache" / "jarvis-playwright")
        )
    with sync_playwright() as pw:
        ensure_chromium(pw.chromium.executable_path, panel, lambda: time.sleep(0.1))
        if panel.stopped:
            raise InterruptedError
        panel.show("working")
        context = pw.chromium.launch_persistent_context(
            profile,
            headless=False,
            chromium_sandbox=True,
            accept_downloads=False,
            service_workers="block",
            no_viewport=True,
        )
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
            if panel.stopped or panel.manual:
                raise InterruptedError
            page.goto(url, wait_until="domcontentloaded", timeout=20000)
            debug_log("Opened dedicated Chromium profile", "tools")
            yield page
        finally:
            context.close()


@contextmanager
def desktop_session(cfg, url, cancel, active):
    if urlsplit(get_llm_backend(cfg).base_url).hostname not in {"127.0.0.1", "::1", "localhost"}:
        raise ValueError("Local model required")
    if not public_https(url):
        raise ValueError("Public HTTPS required")
    with TemporaryDirectory(dir=os.environ["JARVIS_BROWSER_CONTROLS"]) as directory:
        panel = Panel(Path(directory), cancel, active)
        with visible_page(panel, url) as page:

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

            with browser_session(page, approve=approve) as session:
                session.desktop = True
                session.interrupted = lambda: panel.manual or panel.stopped or page.is_closed()
                session.take_over = lambda: (panel.folder / "manual").touch()
                try:
                    yield session
                finally:
                    if panel.manual and not panel.stopped and not page.is_closed():
                        debug_log("Chromium control transferred to user", "tools")
                        panel.show("manual")
                        deadline = time.monotonic() + 900
                        while (
                            not panel.stopped
                            and not page.is_closed()
                            and time.monotonic() < deadline
                        ):
                            pump()


def with_desktop_browser(run):
    @wraps(run)
    def foreground(db, cfg, tts, text, dialogue_memory, *args, **kwargs):
        url = requested_url(cfg, text, kwargs.get("desktop_source"))
        cancel = kwargs.get("cancel_event")
        if cancel and cancel.is_set():
            return None
        with ExitStack() as stack:
            if url and current_browser() is None:
                try:
                    stack.enter_context(
                        desktop_session(cfg, url, cancel, kwargs.get("desktop_active"))
                    )
                except InterruptedError:
                    return None if cancel and cancel.is_set() else "Browser request cancelled."
                except Exception as exc:  # noqa: BLE001 - never fall back to another tool on launch failure
                    debug_log(f"Chromium unavailable ({type(exc).__name__})", "tools")
                    return "Could not open Chromium. Check the desktop app, local model, public HTTPS address and Playwright Chromium installation."
            return run(db, cfg, tts, text, dialogue_memory, *args, **kwargs)

    return foreground
