import sys, os, time, threading, traceback
from pathlib import Path
from jarvis import browser_host as host, load_settings
from jarvis.tools.builtin.browser import controls
from desktop_app.browser_controls import start_browser_controls
from playwright.sync_api import BrowserType
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer

logfile = Path.home() / "results.log"


def note(*s):
    with logfile.open("a", encoding="utf-8") as f:
        print(*s, file=f, flush=True)


assert Path.home().name == "testhome" and sys.frozen
cfg = load_settings()
assert (
    cfg.browser_enabled
    and cfg.ollama_base_url == "http://127.0.0.1:11580"
    and not cfg.tts_enabled
    and not cfg.dictation_enabled
)
url = "https://example.org/"
assert host.public_https(url)
app = QApplication.instance() or QApplication([])
app.setQuitOnLastWindowClosed(False)
ui = start_browser_controls()
original = BrowserType.launch_persistent_context


def fixture(self, path, *a, **kw):
    system = kw.get("executable_path")
    if system:
        assert sys.platform == "linux" and str(system) == "/opt/google/chrome/chrome"
    assert Path(path) == Path.home() / (".jarvis-chromium-system" if system else ".jarvis-chromium")
    assert (
        kw["chromium_sandbox"]
        and not kw["accept_downloads"]
        and not kw["headless"]
        and kw["service_workers"] == "block"
    )
    ctx = original(self, path, *a, **kw)

    def intercept(route):
        if route.request.url == url:
            route.fulfill(
                content_type="text/html; charset=utf-8",
                body="""<h1>Test shop</h1><button onclick="window.testCount++">Pay £30</button><script>window.testCount=0</script>""",
            )
        else:
            route.abort()

    ctx.pages[0].route("**/*", intercept)
    return ctx


BrowserType.launch_persistent_context = fixture
cache = Path.home() / ".cache/jarvis-playwright"
first = not any(cache.glob("chromium-*"))
decisions = (["Deny install", "Allow install"] if first else []) + [
    "Deny",
    "Allow once",
    "Deny",
    "Take over",
]
failed = []
done = threading.Event()


def exercise():
    try:
        if first:
            try:
                with host.desktop_session(cfg, url, None, None):
                    raise AssertionError("Opened before consent")
            except InterruptedError:
                pass
            assert not any(cache.glob("chromium-*"))
            note("PASS denied download")
        with host.desktop_session(cfg, url, None, None) as s:
            assert list(cache.glob("chromium-*"))
            note("PASS installation and first open", s.page.url)
            s.page.evaluate("localStorage.setItem('check','value42')")
            s.seed = 11
            tree = s.snapshot()
            (control,) = controls(tree, []).values()
            assert (
                s.act(tree, control, "", None)[0] == "denied"
                and s.page.evaluate("window.testCount") == 0
                and s.interrupted()
            )
            note("PASS denied effect stopped session")
        with host.desktop_session(cfg, url, None, None) as s:
            s.seed = 11
            for expected, count in [("continue", 1), ("denied", 1)]:
                tree = s.snapshot()
                (control,) = controls(tree, []).values()
                result = s.act(tree, control, "", None)
                note("Pay fixture", result, s.page.evaluate("window.testCount"))
                assert result[0] == expected and s.page.evaluate("window.testCount") == count
        with host.desktop_session(cfg, url, None, None) as s:
            assert s.page.evaluate("localStorage.getItem('check')") == "value42"
            note("PASS profile persistence")
            tree = s.snapshot()
            (control,) = controls(tree, []).values()
            result = s.act(tree, control, "", None)
            assert result[0] == "denied" and s.interrupted()
            try:
                s.snapshot()
            except InterruptedError:
                pass
            else:
                raise AssertionError("Read after takeover")
            note("PASS takeover stops reads and actions")
        assert not decisions
        note("PASS finish closed Chromium")
    except BaseException:
        failed.append(traceback.format_exc())
        note(failed[-1])
    finally:
        done.set()


last = None


def poll():
    global last
    if done.is_set():
        app.exit(int(bool(failed)))
        return
    if not ui.isVisible() or ui.current == last:
        return
    last = ui.current
    note("Panel", ui.status.text(), ui.details.toPlainText()[:138])
    if ui.stop.text() == "Finish":
        QTimer.singleShot(600, ui.stop.click)
        return
    if not ui.allow.isVisible():
        return
    if sys.platform == "linux" and ui.details.toPlainText().startswith(
        "Linux blocked Chromium’s sandbox. Use the installed Google Chrome"
    ):
        note("Allow separate sandboxed browser")
        ui.allow.click()
        return
    if not decisions:
        failed.append("Unexpected confirmation")
        ui.stop.click()
        return
    choice = decisions.pop(0)
    actual = ui.details.toPlainText()
    if ("install" in choice and "Download and install" not in actual) or (
        "install" not in choice and ("Pay" not in actual or url not in actual)
    ):
        failed.append("Wrong action")
        ui.stop.click()
        return
    note("Choose", choice)
    (ui.take if choice == "Take over" else ui.allow if "Allow" in choice else ui.stop).click()


timer = QTimer()
timer.timeout.connect(poll)
timer.start(100)
threading.Thread(target=exercise, daemon=True).start()
QTimer.singleShot(450000, lambda: app.exit(2))
sys.exit(app.exec())
