import sys, os, time, threading, traceback
from pathlib import Path
from jarvis import browser_host as host, load_settings, daemon
from playwright.sync_api import BrowserType
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer
from urllib.parse import urlsplit

logfile = Path.home() / "flow-results.log"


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
app = QApplication.instance() or QApplication([])
app.setQuitOnLastWindowClosed(False)
original = BrowserType.launch_persistent_context
visited = []


def restricted(self, path, *a, **kw):
    system = kw.get("executable_path")
    if system:
        assert sys.platform == "linux" and str(system) == "/opt/google/chrome/chrome"
    assert (
        Path(path) == Path.home() / (".jarvis-chromium-system" if system else ".jarvis-chromium")
        and kw["chromium_sandbox"]
    )
    ctx = original(self, path, *a, **kw)

    def restrict(route):
        request = route.request
        dest = urlsplit(request.url)
        if (
            request.method == "GET"
            and dest.netloc
            in {"www.debian.org", "debian.org", "www.r-project.org", "r-project.org"}
            and not dest.query
            and request.resource_type in ("document", "stylesheet")
        ):
            if request.resource_type == "document":
                visited.append(request.url)
                note("Document", request.url)
            route.fallback()
        else:
            route.abort()

    ctx.pages[0].route("**/*", restrict)
    return ctx


BrowserType.launch_persistent_context = restricted
spoken = []


class Silent:
    enabled = True

    def speak(self, text, completion_callback=None, terminal_callback=None, **kwargs):
        spoken.append(text)
        note("Voice answer", text)
        if terminal_callback:
            terminal_callback()


# No capture, automatic updater or interaction with other Jarvis instances.
def simulated_capture(listener):
    listener.tts = Silent()
    while not listener._should_stop:
        time.sleep(0.05)


daemon.VoiceListener.run = simulated_capture
JarvisSystemTray.cleanup_orphaned_processes = lambda self: None
JarvisSystemTray.check_for_updates = lambda self: None
tray = JarvisSystemTray()
tray.log_signals.new_log.connect(
    lambda msg: note("Daemon:", msg.strip()[:500]) if msg.strip() else None
)
tray.start_daemon()
ui = tray.browser_controls
state = "init"
answers = []
deadline = time.monotonic() + 420
errors = []
voice_done = threading.Event()


def voice():
    try:
        listener = daemon._global_voice_listener
        listener._dispatch_query(
            "According to Debian's website, how many countries were represented at DebConf26, how many events were there in total and how many were workshops?",
            language="en",
            generation=listener._capture_generation,
        )
    except BaseException:
        errors.append(traceback.format_exc())
    finally:
        voice_done.set()


def process():
    global state, deadline
    if time.monotonic() > deadline:
        raise TimeoutError(state)
    if ui.isVisible() and ui.allow.isVisible():
        if sys.platform == "linux" and ui.details.toPlainText().startswith(
            "Linux blocked Chromium’s sandbox. Use the installed Google Chrome"
        ):
            note("Allow separate sandboxed browser")
            ui.allow.click()
            return
        note("Unexpected panel", ui.details.toPlainText())
        ui.stop.click()
        raise AssertionError("Unexpected approval")
    if state == "init":
        if not daemon._global_voice_listener or not daemon._global_voice_listener.is_alive():
            return
        assert tray.is_bundled and tray.is_listening
        note("PASS bundled daemon ready")
        tray.show_chat()
        chat = tray.chat_window
        chat.signals.completed.connect(lambda answer: answers.append(answer))
        chat.input_widget.setPlainText(
            "According to the R Project website, which two languages are the R Foundation statutes available in and which two other open source foundations does it compare its goals to?"
        )
        deadline = time.monotonic() + 420
        chat.send_button.click()
        state = "chat"
    elif state == "chat" and answers:
        note("Chat answer", answers, "silent", not spoken)
        if not (
            answers[0]
            and all(word in answers[0].lower() for word in ["english", "german", "apache", "gnome"])
            and tray.chat_window._messages[-1]["text"] == answers[0]
            and not spoken
            and any("/foundation" in v for v in visited)
        ):
            errors.append("chat")
        deadline = time.monotonic() + 420
        state = "voice"
        threading.Thread(target=voice, daemon=True).start()
    elif state == "voice" and voice_done.is_set():
        if not (
            len(spoken) == 1
            and all(word in spoken[0] for word in ["35", "90", "8"])
            and any("/News/" in v for v in visited)
        ):
            errors.append("voice")
        finish()


def finish():
    timer.stop()
    note("Results", errors, visited)
    tray.quit_app(skip_diary=True)


def poll():
    try:
        process()
    except BaseException:
        errors.append(traceback.format_exc())
        finish()


timer = QTimer()
timer.timeout.connect(poll)
timer.start(150)
tray.run()
note("EXIT", errors)
sys.exit(int(bool(errors)))
