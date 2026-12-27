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
