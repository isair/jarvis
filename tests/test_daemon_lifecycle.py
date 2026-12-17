"""Desktop daemon ownership during shutdown and queued completion."""
import time
from threading import Event, Thread
from unittest.mock import MagicMock

import pytest
from desktop_app import app as app_mod
from jarvis.daemon import request_stop as request_core_stop

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_network")]


@pytest.fixture
def tray(monkeypatch, qapp):
    tray = app_mod.JarvisSystemTray.__new__(app_mod.JarvisSystemTray)
    tray.is_bundled = True
    tray.is_listening = True
    tray.daemon_thread = MagicMock()
    tray.daemon_thread.isFinished.return_value = False
    tray.daemon_process = None
    tray._daemon_stuck = False
    tray._daemon_stop_expected = False
    tray._chat_submit_fn = None
    tray.log_signals = MagicMock()
    tray.face_window = MagicMock()
    tray.toggle_action = MagicMock()
    tray.status_action = MagicMock()
    tray.tray_icon = MagicMock()
    tray.app = MagicMock()
    tray.update_icon = MagicMock()
    tray._set_chat_daemon_status = MagicMock()
    tray._set_face_asleep = MagicMock()
    monkeypatch.setattr(app_mod, "DiaryUpdateDialog", MagicMock())
    clock = MagicMock(wraps=time)
    clock.sleep.return_value = None
    monkeypatch.setattr(app_mod, "time", clock)
    monkeypatch.setattr("jarvis.daemon.request_stop", lambda: None)
    monkeypatch.setattr("jarvis.daemon.set_diary_update_callbacks", lambda **kwargs: None)
    return tray


def test_timeout_retains_owner_and_refuses_restart(tray, monkeypatch):
    worker = tray.daemon_thread
    worker.wait.return_value = False
    tray.stop_daemon(show_diary_dialog=False)
    assert tray.daemon_thread is worker
    tray.start_daemon()
    assert tray.daemon_thread is worker
    assert not tray.is_listening


def test_delayed_completion_cannot_stop_replacement(tray):
    previous = MagicMock()
    previous.isFinished.return_value = True
    current = tray.daemon_thread
    tray._on_daemon_finished(previous)
    assert tray.is_listening
    assert tray.daemon_thread is current


@pytest.mark.parametrize("background_wait", [False, True])
def test_completion_during_stop_wait_is_successful(tray, monkeypatch, background_wait):
    worker = tray.daemon_thread
    completed = False
    observed = []
    def events():
        nonlocal completed
        if not completed:
            completed = True
            if background_wait:
                before = list(app_mod.time.sleep.call_args_list)
                background = Thread(target=lambda: time.sleep(0.001))
                background.start()
                background.join(timeout=5)
                assert not background.is_alive()
                observed.append((before, list(app_mod.time.sleep.call_args_list)))
            worker.isFinished.return_value = True
            tray._on_daemon_finished(worker)
    tray.app.processEvents.side_effect = events
    tray.stop_daemon(show_diary_dialog=True)
    assert tray.daemon_thread is None
    assert not tray.is_listening
    logs = "".join(call.args[0] for call in tray.log_signals.new_log.emit.call_args_list)
    assert "Failed to stop" not in logs
    if background_wait:
        assert observed
        assert all(after == before for before, after in observed), "An unrelated wait entered daemon shutdown waits"


def test_finished_timeout_owner_can_be_restarted(tray, monkeypatch):
    worker = tray.daemon_thread
    worker.wait.return_value = False
    tray.stop_daemon(show_diary_dialog=False)
    worker.isFinished.return_value = True
    tray._on_daemon_finished(worker)
    assert not tray._daemon_alive()


def test_start_is_refused_while_stop_processes_completion(tray, monkeypatch):
    worker = tray.daemon_thread
    def events():
        worker.isFinished.return_value = True
        tray._on_daemon_finished(worker)
        tray.start_daemon()
    tray.app.processEvents.side_effect = events
    factory = MagicMock()
    monkeypatch.setattr(app_mod, "DaemonThread", factory)
    tray.stop_daemon(show_diary_dialog=True)
    assert tray.daemon_thread is None
    assert not tray.is_listening
    assert not factory.called


def test_queued_qthread_completion_preserves_live_replacement(tray, monkeypatch, qapp):
    """Deliver the real Qt signal after restarting a finished worker."""
    import threading

    gates = []
    class ControlledDaemon(app_mod.DaemonThread):
        def __init__(self, signals):
            super().__init__(signals)
            self.gate = threading.Event()
            gates.append(self.gate)
        def run(self):
            self.gate.wait(timeout=5)

    monkeypatch.setattr(app_mod, "DaemonThread", ControlledDaemon)
    monkeypatch.setattr(app_mod.QTimer, "singleShot", lambda *args: None)
    tray.daemon_thread = None
    tray.is_listening = False
    tray.start_daemon()
    first = tray.daemon_thread
    gates[0].set()
    assert first.wait(5000)
    # No event processing yet: first's completion callback remains queued.
    tray.start_daemon()
    second = tray.daemon_thread
    try:
        qapp.processEvents()
        assert tray.daemon_thread is second
        assert tray.is_listening
        assert second.isRunning()
    finally:
        gates[-1].set()
        assert second.wait(5000)
        qapp.processEvents()
    assert tray.daemon_thread is None
    assert not tray.is_listening
    tray._set_chat_daemon_status.assert_called_with("crashed")


@pytest.mark.parametrize("show_diary_dialog", [False, True])
def test_stop_before_bundled_daemon_initialises_does_not_start_it(
    tray, qapp, monkeypatch, tmp_path, show_diary_dialog,
):
    from jarvis import daemon

    startup_attempted = Event()

    class DeferredDaemon(app_mod.DaemonThread):
        def __init__(self, signals):
            super().__init__(signals)
            self.enter_daemon = Event()

        def run(self):
            if self.enter_daemon.wait(5):
                super().run()

        def wait(self, timeout):
            # Release the worker only after the tray has requested Stop.
            self.enter_daemon.set()
            return super().wait(min(timeout, 5000))

    def observe_startup():
        startup_attempted.set()
        raise RuntimeError("Owned startup sentinel")

    monkeypatch.setenv("JARVIS_DAEMON_LOCK", str(tmp_path / "owned.lock"))
    monkeypatch.setattr(daemon, "load_settings", observe_startup)
    monkeypatch.setattr(daemon, "request_stop", request_core_stop)
    monkeypatch.setattr(daemon, "_global_stop_requested", False)
    monkeypatch.setattr(app_mod, "DaemonThread", DeferredDaemon)
    monkeypatch.setattr(app_mod.QTimer, "singleShot", lambda *args: None)
    tray.daemon_thread = None
    tray.is_listening = False

    tray.start_daemon()
    first = tray.daemon_thread

    def open_diary_dialog():
        # Let the new thread enter the daemon while the GUI prepares the dialog.
        assert first.wait(5000)
        return MagicMock()

    monkeypatch.setattr(app_mod, "DiaryUpdateDialog", open_diary_dialog)
    try:
        tray.stop_daemon(show_diary_dialog=show_diary_dialog)
        assert not startup_attempted.is_set(), "The stopped worker read settings and began initialising"
        assert first.isFinished()
        assert tray.daemon_thread is None

        tray.start_daemon()
        replacement = tray.daemon_thread
        assert replacement is not first
        assert replacement.wait(5000)
        assert startup_attempted.is_set(), "The replacement inherited the first worker's Stop"
    finally:
        current = tray.daemon_thread
        if current is not None:
            assert current.wait(5000)
        assert first.wait(5000)
        qapp.processEvents()
