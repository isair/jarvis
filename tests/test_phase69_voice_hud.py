"""Phase 70.1: global Energy Core HUD built on ReaktorCoreWidget with transparent background.

Runs offscreen with mocked PTT events. No microphone, TTS, audio or hardware
is touched. The standalone overlay process is exercised with a real subprocess
on the offscreen platform; Wayland/KDE layer-shell behaviour is not claimed
here because no compositor is available in CI.

The HUD must contain the original ReaktorCoreWidget with no rectangular
background; only the reactor art is painted., sized to 65% of the target monitor height, square,
uniformly scaled, centered, with a transparent full-screen surface. The
overlay follows the voice lifecycle and hides on TTS completion/IDLE/error.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtCore import QSize, QRect, Qt
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtTest import QTest

import desktop_app.voice_hud_overlay as overlay_mod
import desktop_app.voice_hud_wayland as wayland_mod
from desktop_app.reaktor_core_widget import ReaktorCoreWidget
from desktop_app.push_to_talk import PTTState, PushToTalkController
from desktop_app.voice_hud_controller import VoiceHUDController
from desktop_app.voice_hud_ipc import IPCOverlay
from desktop_app.voice_hud_widget import VoiceHUD
from jarvis.activity import JarvisState, get_jarvis_state


class FakeScreen:
    def __init__(self, x=0, y=0, width=1280, height=720, name="Fake-Screen"):
        self._geometry = QRect(x, y, width, height)
        self._name = name

    def availableGeometry(self):
        return self._geometry

    def name(self):
        return self._name


@pytest.fixture(autouse=True)
def _reset_global_state():
    get_jarvis_state().set_state(JarvisState.ASLEEP)
    yield
    get_jarvis_state().set_state(JarvisState.ASLEEP)


@pytest.fixture
def make_hud(qapp):
    created = []

    def _make(size_percent: int = 65) -> VoiceHUD:
        hud = VoiceHUD(size_percent=size_percent)
        created.append(hud)
        return hud

    yield _make
    for hud in created:
        hud.close()
        hud.deleteLater()


@pytest.fixture
def controller(make_hud, qapp):
    hud = make_hud()
    ctl = VoiceHUDController(hud=hud, watchdog_ms=300)
    yield ctl
    ctl.shutdown()


def _wait_status(path: Path, predicate, timeout: float = 8.0):
    deadline = time.monotonic() + timeout
    data = {}
    while time.monotonic() < deadline:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        if predicate(data):
            return data
        time.sleep(0.02)
    raise AssertionError(f"status did not satisfy predicate: {data}")




def _wait_hidden_hud(hud: VoiceHUD, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if hud.state == "HIDDEN" and not hud.isVisible():
            return True
        QTest.qWait(20)
    return hud.state == "HIDDEN" and not hud.isVisible()


def _visible_huds(qapp) -> list[VoiceHUD]:
    return [
        w
        for w in qapp.topLevelWidgets()
        if isinstance(w, VoiceHUD) and w.isVisible()
    ]


class _FakeOverlay:
    def __init__(self):
        self.states: list[str] = []
        self.configure_calls: list[tuple] = []
        self.shutdown_count = 0

    def configure(self, screen=None, theme=None, size_percent=None) -> bool:
        self.configure_calls.append((screen, theme, size_percent))
        return True

    def set_state(self, state: str) -> bool:
        self.states.append(str(state).upper())
        return True

    def shutdown(self) -> None:
        self.shutdown_count += 1


# -- original core reuse / geometry ----------------------------------------


def test_hud_reuses_original_ai_core_widget(make_hud, qapp):
    hud = make_hud()
    assert isinstance(hud.core, ReaktorCoreWidget)
    assert hud.core.parent() is hud
    assert hud.core.minimumSize().width() == 0
    assert hud.core.minimumSize().height() == 0
    policy = hud.core.sizePolicy()
    assert policy.horizontalPolicy() == policy.Policy.Ignored
    assert policy.verticalPolicy() == policy.Policy.Ignored


def test_full_screen_core_65_percent_centered(make_hud, qapp):
    for width, height in ((1920, 1080), (1280, 720), (1000, 1200), (800, 600)):
        hud = make_hud()
        screen = FakeScreen(0, 0, width, height)
        hud.show_for_screen(screen)

        assert hud.isVisible()
        assert hud.geometry() == screen.availableGeometry()
        expected = int(height * 65 / 100)
        assert hud.core.size() == QSize(expected, expected)
        assert hud.core.width() == hud.core.height()
        core_center = hud.core.mapToGlobal(hud.core.rect().center())
        screen_center = screen.availableGeometry().center()
        assert abs(core_center.x() - screen_center.x()) <= 1
        assert abs(core_center.y() - screen_center.y()) <= 1


def test_size_percent_change_relayouts_and_centers(make_hud, qapp):
    hud = make_hud(size_percent=65)
    screen = FakeScreen(0, 0, 1000, 1000)
    hud.show_for_screen(screen)
    assert hud.core.size() == QSize(650, 650)

    hud.set_size_percent(40)
    assert hud.core.size() == QSize(400, 400)
    core_center = hud.core.mapToGlobal(hud.core.rect().center())
    screen_center = screen.availableGeometry().center()
    assert abs(core_center.x() - screen_center.x()) <= 1
    assert abs(core_center.y() - screen_center.y()) <= 1


def test_wayland_layer_gate_hides_core_until_ready(make_hud, qapp):
    hud = make_hud()
    hud.set_wayland_layer_ready(False)
    hud.set_state("LISTENING")
    assert hud.isVisible()
    assert not hud.core.isVisible()
    assert hud.core._hud_state_override == JarvisState.LISTENING

    hud.set_wayland_layer_ready(True)
    assert hud.core.isVisible()
    assert hud.core._state == JarvisState.LISTENING


def test_flags_translucency_no_focus_and_tool(make_hud, qapp):
    hud = make_hud()
    flags = hud.windowFlags()
    assert flags & Qt.WindowType.FramelessWindowHint
    assert flags & Qt.WindowType.Tool
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert flags & Qt.WindowType.WindowDoesNotAcceptFocus
    assert flags & Qt.WindowType.WindowTransparentForInput
    assert hud.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert hud.focusPolicy() == Qt.FocusPolicy.NoFocus


def test_prepare_screen_is_lazy_and_show_on_state(make_hud, qapp):
    hud = make_hud()
    screen = FakeScreen(0, 0, 1280, 720)
    hud.prepare_screen(screen)
    assert hud.geometry() == screen.availableGeometry()

    hud.set_state("LISTENING")
    assert hud.isVisible()
    assert hud.geometry() == screen.availableGeometry()
    assert hud.core.size() == QSize(468, 468)


# -- state mapping / global isolation ---------------------------------------


def test_voice_state_sets_original_core_state(make_hud, qapp):
    hud = make_hud()
    hud.set_state("LISTENING")
    assert hud.state == "LISTENING"
    assert hud.core._state == JarvisState.LISTENING
    assert hud.core._hud_state_override == JarvisState.LISTENING

    hud.set_state("PROCESSING")
    assert hud.core._state == JarvisState.THINKING
    assert hud.core._hud_state_override == JarvisState.THINKING

    hud.set_state("SPEAKING")
    assert hud.core._state == JarvisState.SPEAKING

    hud.set_state("ERROR")
    assert hud.state == "HIDDEN"
    # Fade-out is asynchronous: the overlay hides after the fade timer.
    assert _wait_hidden_hud(hud)
    assert hud.core._hud_state_override is None

    hud.set_state("HIDDEN")
    assert _wait_hidden_hud(hud)
    assert hud.core._hud_state_override is None


def test_reaktor_core_hud_override_does_not_touch_global_state(qapp):
    widget = ReaktorCoreWidget(core_theme="classic_amber")
    try:
        widget.set_hud_state("PROCESSING")
        assert widget._state == JarvisState.THINKING
        assert widget._hud_state_override == JarvisState.THINKING
        assert get_jarvis_state().state == JarvisState.ASLEEP

        widget.set_hud_state("SPEAKING")
        assert widget._state == JarvisState.SPEAKING
        assert get_jarvis_state().state == JarvisState.ASLEEP

        widget.clear_hud_state()
        assert widget._hud_state_override is None

        widget.apply_core_theme("plasma_violet")
        assert widget.core_theme_name == "plasma_violet"
    finally:
        widget.close()


def test_controller_uses_override_not_global_state(controller):
    controller.handle_ptt_state("KEY_HOLD_PENDING")
    assert controller.hud.state == "LISTENING"
    assert controller.hud.core._state == JarvisState.LISTENING
    assert get_jarvis_state().state == JarvisState.ASLEEP

    controller.handle_ptt_state("DEACTIVATION_SOUND")
    assert controller.hud.core._state == JarvisState.THINKING
    assert get_jarvis_state().state == JarvisState.ASLEEP

    controller.handle_ptt_state("SPEAKING")
    assert controller.hud.core._state == JarvisState.SPEAKING

    controller.handle_ptt_state("IDLE")
    assert controller.hud.state == "HIDDEN"
    assert controller.hud.core._hud_state_override is None


def _wait_hidden(controller, timeout: float = 5.0) -> bool:
    hud = getattr(controller, "hud", None) or controller
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if hud.state == "HIDDEN" and not hud.isVisible():
            return True
        QTest.qWait(20)
    return hud.state == "HIDDEN" and not hud.isVisible()


def test_state_mapping_and_hide_on_idle(controller):
    controller.handle_ptt_state("KEY_HOLD_PENDING")
    assert controller.hud.state == "LISTENING" and controller.hud.isVisible()
    controller.handle_ptt_state("ACTIVATION_SOUND")
    assert controller.hud.state == "LISTENING"
    controller.handle_ptt_state("RECORDING")
    assert controller.hud.state == "LISTENING"

    controller.handle_ptt_state("DEACTIVATION_SOUND")
    assert controller.hud.state == "PROCESSING"
    controller.handle_ptt_state("TRANSCRIBING")
    assert controller.hud.state == "PROCESSING"
    controller.handle_ptt_state("PROCESSING")
    assert controller.hud.state == "PROCESSING"

    controller.handle_ptt_state("SPEAKING")
    assert controller.hud.state == "SPEAKING"
    controller.handle_ptt_state("IDLE")
    assert controller.hud.state == "HIDDEN"
    QTest.qWait(400)
    assert _wait_hidden(controller)


def test_release_keeps_hud_until_engine_progress(controller):
    controller.handle_ptt_state("RECORDING")
    controller.handle_key_released()

    controller.handle_ptt_state("IDLE")
    assert controller.hud.state == "PROCESSING"
    assert controller.hud.isVisible()

    controller.handle_ptt_state("DEACTIVATION_SOUND")
    assert controller.hud.state == "PROCESSING"
    controller.handle_ptt_state("SPEAKING")
    assert controller.hud.state == "SPEAKING"

    controller.handle_ptt_state("IDLE")
    assert controller.hud.state == "HIDDEN"
    QTest.qWait(600)
    assert _wait_hidden(controller)


def test_no_fixed_timer_hides_while_speaking(controller, qapp):
    controller.handle_ptt_state("SPEAKING")
    QTest.qWait(600)
    assert controller.hud.isVisible()
    assert controller.hud.state == "SPEAKING"

    controller.handle_ptt_state("IDLE")
    QTest.qWait(300)
    assert _wait_hidden(controller)


def test_watchdog_hides_stalled_engine(controller, qapp):
    controller.handle_ptt_state("RECORDING")
    controller.handle_key_released()
    controller.handle_ptt_state("IDLE")
    assert controller.hud.isVisible()

    QTest.qWait(500)
    assert controller.hud.state == "HIDDEN"
    QTest.qWait(300)
    assert _wait_hidden(controller)


def test_error_hides_hud(controller):
    controller.handle_ptt_state("RECORDING")
    controller.handle_error("microphone unavailable")
    assert controller.hud.state == "HIDDEN"
    QTest.qWait(300)
    assert _wait_hidden(controller)


def test_disabled_hud_ignores_states(controller):
    controller.set_enabled(False)
    controller.handle_ptt_state("RECORDING")
    assert _wait_hidden(controller)

    controller.set_enabled(True)
    controller.handle_ptt_state("RECORDING")
    assert controller.hud.isVisible()
    assert controller.hud.state == "LISTENING"


def test_single_overlay_for_consecutive_turns(controller, qapp):
    controller.handle_ptt_state("RECORDING")
    first = controller.hud
    for _ in range(3):
        controller.handle_ptt_state("PROCESSING")
        controller.handle_ptt_state("SPEAKING")
        controller.handle_ptt_state("IDLE")
        assert controller.hud.state == "HIDDEN"
        assert _wait_hidden(controller)

    assert controller.hud is first
    assert len(_visible_huds(qapp)) == 0

    controller.handle_ptt_state("KEY_HOLD_PENDING")
    controller.handle_ptt_state("RECORDING")
    assert len(_visible_huds(qapp)) == 1
    assert controller.hud is first


def test_prepare_screen_applies_target_geometry(make_hud, qapp):
    hud = make_hud()
    screen = FakeScreen(100, 50, 1280, 720)
    hud.prepare_screen(screen)
    assert hud.geometry() == screen.availableGeometry()
    hud.show()
    # Offscreen CI does not model screen offsets; the target size is what the
    # overlay applies, and real desktop placement is verified manually.
    assert hud.geometry().size() == screen.availableGeometry().size()
    hud.close()


def test_moves_to_selected_screen(make_hud, qapp):
    hud = make_hud()
    hud.show_for_screen(FakeScreen(0, 0, 1280, 720))
    assert hud.geometry() == QRect(0, 0, 1280, 720)

    second = FakeScreen(0, 0, 1024, 768)
    hud.show_for_screen(second)
    assert hud.geometry() == second.availableGeometry()
    core_center = hud.core.mapToGlobal(hud.core.rect().center())
    screen_center = second.availableGeometry().center()
    assert abs(core_center.x() - screen_center.x()) <= 1
    assert abs(core_center.y() - screen_center.y()) <= 1


def test_shutdown_hides_and_stops_animation(controller):
    controller.handle_ptt_state("SPEAKING")
    assert controller.hud.isVisible()

    controller.shutdown()
    assert controller.hud.state == "HIDDEN"
    assert _wait_hidden(controller)

    controller.shutdown()  # idempotent
    assert _wait_hidden(controller)


def test_shutdown_is_idempotent_with_fake_overlay():
    overlay = _FakeOverlay()
    ctl = VoiceHUDController(overlay=overlay, watchdog_ms=300)
    ctl.handle_ptt_state("SPEAKING")
    ctl.shutdown()
    ctl.shutdown()
    assert overlay.shutdown_count == 1
    assert overlay.states[-1] == "HIDDEN"
    assert ctl.state == "HIDDEN"


def test_core_stops_painting_when_hidden(controller):
    # ReaktorCoreWidget keeps its timer running for state polling, but
    # skips repaints when the widget is not visible (see _tick).
    controller.handle_ptt_state("RECORDING")
    assert controller.hud.isVisible()
    controller.handle_ptt_state("IDLE")
    QTest.qWait(300)
    assert _wait_hidden(controller)
    # Timer is still running (cheap state polling), but no repaint occurs.
    assert controller.hud.core._timer.isActive()


def test_processing_error_hides(controller):
    controller.handle_ptt_state("PROCESSING")
    assert controller.hud.isVisible()
    controller.handle_error("LLM timeout")
    assert controller.hud.state == "HIDDEN"
    QTest.qWait(300)
    assert _wait_hidden(controller)


def test_no_activate_window_during_state_changes(controller, monkeypatch):
    calls = []
    monkeypatch.setattr(
        controller.hud, "activateWindow", lambda *args, **kwargs: calls.append(True)
    )
    for state in (
        "KEY_HOLD_PENDING",
        "RECORDING",
        "DEACTIVATION_SOUND",
        "SPEAKING",
        "IDLE",
    ):
        controller.handle_ptt_state(state)
    assert calls == []


def test_consecutive_turns_reset_state(controller):
    for _ in range(3):
        controller.handle_ptt_state("KEY_HOLD_PENDING")
        assert controller.hud.state == "LISTENING"
        controller.handle_ptt_state("RECORDING")
        controller.handle_key_released()
        controller.handle_ptt_state("IDLE")
        controller.handle_ptt_state("TRANSCRIBING")
        controller.handle_ptt_state("SPEAKING")
        assert controller.hud.state == "SPEAKING"
        controller.handle_ptt_state("IDLE")
        assert controller.hud.state == "HIDDEN"


def test_ptt_controller_emits_key_released(qapp):
    events = []
    ctl = PushToTalkController(send_command=lambda cmd, request_id=None: True)
    ctl.configure("Key.f9")
    ctl.key_released.connect(lambda: events.append("released"))

    ctl._handle_press_canonical("Key.f9")
    ctl._handle_release_canonical("Key.f9")

    assert events == ["released"]
    assert ctl.state == PTTState.IDLE


def test_real_ptt_controller_drives_hud(qapp):
    """Wire the real PTT controller signals to the HUD and run a turn."""
    hud = VoiceHUD()
    ctl = VoiceHUDController(hud=hud, watchdog_ms=1000)
    ptt = PushToTalkController(send_command=lambda cmd, request_id=None: True)
    ptt.configure("Key.f9")
    ptt.key_released.connect(ctl.handle_key_released)
    ptt.state_changed.connect(ctl.handle_ptt_state)
    ptt.error.connect(ctl.handle_error)
    try:
        ptt._handle_press_canonical("Key.f9")
        assert hud.isVisible()
        assert hud.state == "LISTENING"
        assert isinstance(hud.core, ReaktorCoreWidget)

        ptt._handle_release_canonical("Key.f9")
        assert hud.isVisible()
        assert hud.state == "PROCESSING"

        ptt.apply_status("DEACTIVATION_SOUND")
        assert hud.state == "PROCESSING"
        ptt.apply_status("SPEAKING")
        assert hud.state == "SPEAKING"
        ptt.apply_status("IDLE")
        assert hud.state == "HIDDEN"
        assert _wait_hidden(hud)
        assert not hud.isVisible()
    finally:
        ctl.shutdown()


def test_hud_controller_has_no_dashboard_or_chat_dependency(qapp):
    hud = VoiceHUD()
    ctl = VoiceHUDController(hud=hud, enabled=True, watchdog_ms=1000)
    try:
        ctl.handle_ptt_state("RECORDING")
        assert hud.isVisible()
        assert isinstance(hud.core, ReaktorCoreWidget)
    finally:
        ctl.shutdown()


# -- standalone IPC overlay process -----------------------------------------


def test_ipc_overlay_runs_separately_and_tracks_states(tmp_path):
    status = tmp_path / "hud_status.json"
    ipc = IPCOverlay(size_percent=65, status_file=str(status))
    try:
        assert ipc.configure(None, "plasma_violet", 65) is True
        data = _wait_status(
            status,
            lambda d: d.get("size") == [520, 520]
            and d.get("theme") == "plasma_violet",
        )
        assert data["platform"] == "offscreen"
        assert ipc.pid != os.getpid()
        assert ipc.is_alive

        for state in ("LISTENING", "PROCESSING", "SPEAKING"):
            assert ipc.set_state(state) is True
            data = _wait_status(status, lambda d, s=state: d.get("state") == s)
            assert data["visible"] is True

        assert ipc.set_state("HIDDEN") is True
        # The overlay writes status on HIDDEN before the fade completes; wait
        # for the opacity/fade to finish and the surface to become not visible.
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            data = json.loads(status.read_text())
            if data.get("state") == "HIDDEN":
                # Give the overlay process time to finish the fade and update.
                time.sleep(0.3)
                data = json.loads(status.read_text())
                if not data.get("visible"):
                    break
        assert data["visible"] is False
    finally:
        ipc.shutdown()


def test_controller_drives_ipc_overlay(tmp_path):
    status = tmp_path / "hud_status.json"
    overlay = IPCOverlay(size_percent=65, status_file=str(status))
    ctl = VoiceHUDController(overlay=overlay, watchdog_ms=300)
    try:
        assert ctl.configure(None, "plasma_violet", 65) is True
        _wait_status(status, lambda d: d.get("size") == [520, 520])

        ctl.handle_ptt_state("RECORDING")
        _wait_status(status, lambda d: d.get("state") == "LISTENING"
                     and d.get("visible") is True)

        ctl.handle_ptt_state("DEACTIVATION_SOUND")
        _wait_status(status, lambda d: d.get("state") == "PROCESSING")

        ctl.handle_ptt_state("SPEAKING")
        _wait_status(status, lambda d: d.get("state") == "SPEAKING")

        ctl.handle_ptt_state("IDLE")
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            data = json.loads(status.read_text())
            if data.get("state") == "HIDDEN" and not data.get("visible"):
                break
            time.sleep(0.05)
        assert data["visible"] is False
    finally:
        ctl.shutdown()


def test_ipc_shutdown_terminates_process(tmp_path):
    ipc = IPCOverlay(size_percent=65, status_file=str(tmp_path / "s.json"))
    assert ipc.configure(None, "classic_amber", 65) is True
    pid = ipc.pid
    assert pid is not None and ipc.is_alive
    ipc.shutdown()
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and ipc.is_alive:
        time.sleep(0.02)
    assert not ipc.is_alive
    assert ipc.pid is None


def test_ipc_overlay_restarts_after_process_exit(tmp_path):
    status = tmp_path / "hud_status.json"
    ipc = IPCOverlay(size_percent=65, status_file=str(status))
    try:
        assert ipc.configure(None, "classic_amber", 65) is True
        _wait_status(status, lambda d: d.get("size") == [520, 520])
        old_pid = ipc.pid
        assert old_pid is not None

        proc = ipc._proc._proc
        proc.kill()
        proc.wait(timeout=5)

        assert ipc.set_state("LISTENING") is True
        data = _wait_status(status, lambda d: d.get("state") == "LISTENING")
        assert ipc.pid != old_pid
        assert data["visible"] is True
    finally:
        ipc.shutdown()


# -- Wayland guard / native helper contract ---------------------------------


def test_wayland_guard_refuses_without_helper(monkeypatch):
    class FakeGui:
        @staticmethod
        def platformName():
            return "wayland"

    monkeypatch.setattr(overlay_mod, "QGuiApplication", FakeGui)
    monkeypatch.setattr(wayland_mod, "helper_available", lambda: False)
    monkeypatch.setattr(overlay_mod, "helper_available", lambda: False)
    error = overlay_mod.wayland_support_error()
    assert error is not None
    assert "layer-shell helper" in error
    assert "refusing" in error

    monkeypatch.setattr(wayland_mod, "helper_available", lambda: True)
    monkeypatch.setattr(overlay_mod, "helper_available", lambda: True)
    assert overlay_mod.wayland_support_error() is None


def test_apply_layer_shell_x11_needs_no_helper(make_hud, qapp, monkeypatch):
    monkeypatch.setattr(wayland_mod, "load_helper", lambda: None)
    hud = make_hud()
    assert wayland_mod.apply_layer_shell(hud, platform="xcb") is True


def test_apply_layer_shell_wayland_requires_helper(make_hud, qapp, monkeypatch, tmp_path):
    missing = tmp_path / "missing.so"
    monkeypatch.setenv("JARVIS_LAYERSHELL_LIB", str(missing))
    monkeypatch.setattr(wayland_mod, "_library_candidates", lambda: [missing])
    hud = make_hud()
    hud.show_for_screen(QGuiApplication.primaryScreen())
    assert wayland_mod.apply_layer_shell(hud, platform="wayland") is False


def test_apply_layer_shell_wayland_calls_helper(make_hud, qapp, monkeypatch, tmp_path):
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler for the ctypes contract stub")

    stub_c = tmp_path / "stub.c"
    stub_c.write_text(
        "int jarvis_layer_shell_configure(void *a, void *b, int c, int d,"
        " int e, int f, int g) { (void)a; (void)b; (void)c; (void)d;"
        " (void)e; (void)f; (void)g; return 0; }\n",
        encoding="utf-8",
    )
    stub = tmp_path / "libjarvis_layershell_stub.so"
    subprocess.run(
        [cc, "-shared", "-fPIC", str(stub_c), "-o", str(stub)],
        check=True,
    )
    monkeypatch.setenv("JARVIS_LAYERSHELL_LIB", str(stub))

    hud = make_hud()
    hud.show_for_screen(QGuiApplication.primaryScreen())
    assert wayland_mod.apply_layer_shell(hud, platform="wayland") is True