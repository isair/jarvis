"""Desktop daemon ownership during shutdown and queued completion."""
import time
from threading import Event, Thread
from unittest.mock import MagicMock

import pytest
from desktop_app import app as app_mod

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


@pytest.fixture
def bundled_chat(tray, monkeypatch, qapp):
    from types import MethodType

    tray.daemon_thread = None
    tray.is_listening = False
    tray.chat_window = None
    tray._chat_daemon_status = "stopped"
    tray._chat_cancel_fn = None
    tray._chat_control_fn = None
    tray._sync_voice_pause_controls = MagicMock()
    tray._set_chat_daemon_status = MethodType(app_mod.JarvisSystemTray._set_chat_daemon_status, tray)
    workers = []

    class ControlledDaemon(app_mod.DaemonThread):
        def __init__(self, signals):
            super().__init__(signals)
            self.ready_gate = Event()
            self.ready_sent = Event()
            self.finish_gate = Event()
            workers.append(self)

        def run(self):
            if self.ready_gate.wait(5):
                self.chat_ready.emit()
                self.ready_sent.set()
                self.finish_gate.wait(5)

    monkeypatch.setattr(app_mod, "DaemonThread", ControlledDaemon)
    monkeypatch.setattr(app_mod.QTimer, "singleShot", lambda *args: None)
    yield tray
    for worker in workers:
        worker.ready_gate.set()
        worker.finish_gate.set()
        assert worker.wait(5000)
    qapp.processEvents()
    if tray.chat_window is not None:
        tray.chat_window.close()


def test_bundled_chat_follows_current_conversation_readiness(bundled_chat, qapp, monkeypatch):
    hot_window = [{"role": "user", "content": "Turn from the previous daemon"}]
    monkeypatch.setattr("desktop_app.chat_window.get_hot_window_messages", lambda: hot_window)
    tray = bundled_chat
    tray.start_daemon()
    tray.show_chat()
    window = tray.chat_window
    assert not window.input_widget.isEnabled(), "Chat accepted input before its conversation existed"
    assert "starting" in window._status_label.text().lower()
    assert "Turn from the previous daemon" not in window.transcript_text()

    hot_window[:] = [{"role": "user", "content": "Turn from the current daemon"}]
    worker = tray.daemon_thread
    worker.ready_gate.set()
    assert worker.ready_sent.wait(5)
    qapp.processEvents()
    assert window.input_widget.isEnabled(), "Chat remained unavailable after initialisation"
    assert "Turn from the current daemon" in window.transcript_text()
    tray.show_chat()
    assert window.transcript_text().count("Turn from the current daemon") == 1


def test_bundled_chat_keeps_stop_status_when_readiness_arrives(bundled_chat, qapp):
    tray = bundled_chat
    tray.start_daemon()
    worker = tray.daemon_thread
    worker.ready_gate.set()
    assert worker.ready_sent.wait(5)

    tray._daemon_stop_expected = True
    tray._set_chat_daemon_status("stopping")
    qapp.processEvents()
    tray.show_chat()
    assert not tray.chat_window.input_widget.isEnabled(), "Reopening Chat bypassed the Stop status"
    assert "stopping" in tray.chat_window._status_label.text().lower()


def test_old_bundled_conversation_cannot_enable_chat_for_replacement(bundled_chat, qapp):
    tray = bundled_chat
    tray.start_daemon()
    first = tray.daemon_thread
    first.ready_gate.set()
    assert first.ready_sent.wait(5)
    first.finish_gate.set()
    assert first.wait(5000)

    # Qt has not delivered the old worker's readiness or completion yet.
    tray.start_daemon()
    second = tray.daemon_thread
    qapp.processEvents()
    tray.show_chat()
    assert second is not first
    assert not tray.chat_window.input_widget.isEnabled(), "The old worker enabled Chat for its replacement"

    second.ready_gate.set()
    assert second.ready_sent.wait(5)
    qapp.processEvents()
    assert tray.chat_window.input_widget.isEnabled()
