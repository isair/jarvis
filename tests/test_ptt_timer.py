"""Regression tests for the bundled-mode PTT poller timer."""

from PyQt6.QtTest import QTest

from desktop_app.app import JarvisSystemTray


def test_ptt_poll_timer_is_parentless_single_shot_and_stopped(qapp):
    tray = JarvisSystemTray.__new__(JarvisSystemTray)

    tray._start_ptt_poll_timer()
    timer = tray._ptt_poll_timer
    assert timer is not None
    assert timer.parent() is None
    assert timer.isActive()

    # Starting again must not create a second timer or duplicate the slot.
    tray._start_ptt_poll_timer()
    assert tray._ptt_poll_timer is timer

    # Let the poller fire at least once; it must not crash on a bare tray stub.
    QTest.qWait(300)
    assert timer.isActive()

    tray._stop_ptt_poll_timer()
    assert not timer.isActive()
    assert tray._ptt_poll_timer is None


def test_app_apply_speech_mode_sends_ipc(qapp):
    from desktop_app.app import JarvisSystemTray
    tray = JarvisSystemTray.__new__(JarvisSystemTray)
    commands = []
    tray._send_ptt_command = commands.append
    tray._apply_speech_mode("push_to_talk")
    assert commands == ["mode:push_to_talk"]
    tray._apply_speech_mode("wake_word")
    assert commands[-1] == "mode:wake_word"


def test_ptt_controller_falls_back_to_focused_events(qapp):
    from desktop_app.push_to_talk import PushToTalkController
    controller = PushToTalkController(send_command=lambda _c: None,
                                      play_sound=lambda _s: None,
                                      global_capture=False)
    controller.start()
    try:
        assert controller._focus_filter_installed is True
        assert controller._listener is None
    finally:
        controller.shutdown()


def test_ptt_activation_status_confirms_after_sound(qapp):
    from desktop_app.app import JarvisSystemTray

    class Sound:
        last_error = None
        def play(self, name):
            assert name == "ptt_activate"
            return True

    class Controller:
        def apply_status(self, state):
            self.last = state

    tray = JarvisSystemTray.__new__(JarvisSystemTray)
    tray._sound_player = Sound()
    tray._ptt_controller = Controller()
    class Dash:
        def append_activity(self, text):
            pass
    tray.dashboard_window = Dash()
    commands = []
    tray._send_ptt_command = commands.append
    tray._on_ptt_daemon_status('__PTT_STATUS__:{"state": "ACTIVATION_SOUND"}')
    QTest.qWait(350)
    assert commands == ["confirm_activation"]
