"""Jarvis HUD dashboard tests (offscreen Qt)."""

import json
import math
import os
import shutil
import time
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QApplication, QLabel

from jarvis import mic_level
from jarvis.activity import JarvisState, get_jarvis_state
from jarvis.performance import PerformanceRecord
from desktop_app.ai_core_widget import CORE_THEMES
from desktop_app.core_previews import preview_path
from desktop_app.dashboard_window import DashboardWindow, PerformanceDialog


def _completed_data(**overrides):
    record = PerformanceRecord(persist=False)
    record.mark_stt_end()
    record.mark_text_ready("Das ist ein Test.")
    record.add_phase("routing", 12)
    record.add_phase("stt", 80)
    record.add_phase("llm_generation", 900)
    record.add_phase("tts_synthesis", 30)
    record.add_phase("audio_download", 5)
    record.mark_playback_start()
    record.add_phase("playback", 40)
    record.mark_playback_end()
    data = record.finish("completed")
    data.update(overrides)
    return data


@pytest.fixture
def dashboard(qapp, tmp_path):
    window = DashboardWindow(performance_path=tmp_path / "perf.json")
    # Deterministic tests: drive timers explicitly instead of racing them.
    window._timer.stop()
    window._status_timer.stop()
    window._performance_timer.stop()
    window._lm_connected = True
    window._lm_checked = True
    window._mic_available = True
    window._tts_available = True
    window._update_status_cards()
    yield window
    window.close()


def _state(monkeypatch, state):
    monkeypatch.setattr(
        "jarvis.activity.get_jarvis_state",
        lambda: SimpleNamespace(state=state),
    )


def _mark_ready(dashboard):
    dashboard._lm_connected = True
    dashboard._ha_state = "connected"
    dashboard._mic_available = True
    dashboard._tts_available = True
    dashboard._update_status_cards()


def _wait_mic_level(path, expected, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = mic_level.read_mic_level(max_age_s=1.0, path=path)
        if value is not None and abs(value - expected) < 1e-4:
            return value
        time.sleep(0.01)
    raise AssertionError(f"mic level {expected} not visible in {path}")


def test_dashboard_core_uses_live_mic_level(dashboard, tmp_path, monkeypatch):
    path = tmp_path / "mic_level"
    monkeypatch.setattr(mic_level, "MIC_LEVEL_PATH", path)
    mic_level.update_mic_level(0.8)
    _wait_mic_level(path, 0.8)
    monkeypatch.setattr(
        "desktop_app.ai_core_widget.get_jarvis_state",
        lambda: SimpleNamespace(state=JarvisState.LISTENING),
    )
    core = dashboard.core
    core._timer.stop()
    core._last_mic_read = 0.0
    core._tick()
    assert core._target_mic == pytest.approx(0.8)


def test_dashboard_core_falls_back_to_synthetic_when_stale(dashboard, tmp_path, monkeypatch):
    path = tmp_path / "stale_level"
    path.write_text("0.9\n")
    os.utime(path, (0, 0))
    monkeypatch.setattr(mic_level, "MIC_LEVEL_PATH", path)
    monkeypatch.setattr(
        "desktop_app.ai_core_widget.get_jarvis_state",
        lambda: SimpleNamespace(state=JarvisState.LISTENING),
    )
    core = dashboard.core
    core._timer.stop()
    core._last_mic_read = 0.0
    core._tick()
    assert core._target_mic == pytest.approx(
        0.35 + 0.65 * abs(math.sin(core._elapsed * 12))
    )


def test_dashboard_core_is_zero_when_stale_and_idle(dashboard, tmp_path, monkeypatch):
    path = tmp_path / "stale_idle_level"
    path.write_text("0.9\n")
    os.utime(path, (0, 0))
    monkeypatch.setattr(mic_level, "MIC_LEVEL_PATH", path)
    monkeypatch.setattr(
        "desktop_app.ai_core_widget.get_jarvis_state",
        lambda: SimpleNamespace(state=JarvisState.IDLE),
    )
    core = dashboard.core
    core._timer.stop()
    core._last_mic_read = 0.0
    core._tick()
    assert core._target_mic == 0.0


def test_dashboard_has_four_status_cards_and_no_activity_log(dashboard):
    assert set(dashboard.status_cards) == {
        "microphone", "ai", "speech", "home_assistant"
    }
    assert not hasattr(dashboard, "system_cards")
    assert not hasattr(dashboard, "activity_list")
    assert not hasattr(dashboard, "last_input_label")
    assert not hasattr(dashboard, "last_response_label")

    texts = " ".join(label.text() for label in dashboard.findChildren(QLabel))
    upper = texts.upper()
    assert "ACTIVITY TIMELINE" not in upper
    assert "LAST INPUT" not in upper
    assert "LAST RESPONSE" not in upper


def test_read_system_metrics_returns_compact_values(monkeypatch):
    import socket

    import psutil
    from desktop_app import dashboard_window
    from jarvis.tools.builtin import system_info

    monkeypatch.setattr(psutil, "cpu_percent", lambda interval=None: 42.0)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: SimpleNamespace(
            percent=51.0, total=16 * 1024 ** 3, available=7 * 1024 ** 3
        ),
    )
    monkeypatch.setattr(
        psutil,
        "disk_usage",
        lambda path: SimpleNamespace(
            percent=76.0, total=500 * 1024 ** 3, free=100 * 1024 ** 3
        ),
    )
    monkeypatch.setattr(
        psutil,
        "net_if_addrs",
        lambda: {
            "lo": [SimpleNamespace(family=socket.AF_INET, address="127.0.0.1")],
            "eth0": [SimpleNamespace(family=socket.AF_INET, address="192.168.1.5")],
        },
    )
    monkeypatch.setattr(
        system_info,
        "_gpu_info",
        lambda: {"available": True, "gpus": [{"name": "Test GPU [0000:01:00.0]"}]},
    )

    metrics = dashboard_window._read_system_metrics()
    assert metrics["cpu"] == 42.0
    assert metrics["ram"]["percent"] == 51.0
    assert metrics["gpu"] == "Test GPU"
    assert metrics["disk"]["percent"] == 76.0
    assert metrics["network"] == "192.168.1.5"
    assert metrics["details"]["network_interface"] == "eth0"


def test_dashboard_system_metrics_worker_updates_panel(dashboard, monkeypatch):
    metrics = {
        "cpu": 42.0,
        "ram": {"percent": 51.0, "total": 16 * 1024 ** 3, "available": 7 * 1024 ** 3},
        "gpu": "Test GPU",
        "disk": {"percent": 76.0, "total": 500 * 1024 ** 3, "free": 100 * 1024 ** 3},
        "network": "192.168.1.5",
        "details": {"gpu_name": "Test GPU", "network_interface": "eth0"},
    }
    monkeypatch.setattr(
        "desktop_app.dashboard_window._read_system_metrics", lambda: metrics
    )

    dashboard._refresh_system_metrics()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if dashboard.system_panel.cpu_value.text() == "42%":
            break
        time.sleep(0.01)

    assert dashboard.system_panel.cpu_value.text() == "42%"
    assert dashboard.system_panel.ram_value.text() == "51%"
    assert dashboard.system_panel.gpu_value.text() == "Test GPU"
    assert dashboard.system_panel.disk_value.text() == "76%"
    assert dashboard.system_panel.network_value.text() == "192.168.1.5"
    assert dashboard._system_metrics_refresh_active is False


def test_dashboard_offscreen_renders_system_and_performance(dashboard):
    dashboard.system_panel.set_metrics({
        "cpu": 33.0,
        "ram": {"percent": 44.0, "total": 16 * 1024 ** 3, "available": 8 * 1024 ** 3},
        "gpu": "Test GPU",
        "disk": {"percent": 61.0, "total": 500 * 1024 ** 3, "free": 200 * 1024 ** 3},
        "network": "192.168.1.5",
        "details": {},
    })
    dashboard.update_performance(_completed_data(), {})
    dashboard.show()
    QApplication.processEvents()
    image = dashboard.grab()
    assert not image.isNull()
    assert image.width() >= 760
    assert image.height() >= 780
    assert dashboard.system_panel.isVisible()
    assert dashboard.performance_panel.stt_value.text() == "80 ms"
    assert dashboard.performance_panel.llm_value.text() == "900 ms"


def test_dashboard_system_panel_shows_values_and_missing(dashboard):
    panel = dashboard.system_panel
    panel.set_metrics({
        "cpu": 42.6,
        "ram": {"percent": 51.2, "total": 16 * 1024 ** 3, "available": 7 * 1024 ** 3},
        "gpu": "Test GPU",
        "disk": {"percent": 76.4, "total": 500 * 1024 ** 3, "free": 100 * 1024 ** 3},
        "network": "192.168.1.5",
        "details": {"gpu_name": "Test GPU", "network_interface": "eth0"},
    })
    assert panel.cpu_value.text() == "43%"
    assert panel.ram_value.text() == "51%"
    assert panel.gpu_value.text() == "Test GPU"
    assert panel.disk_value.text() == "76%"
    assert panel.network_value.text() == "192.168.1.5"
    assert "Test GPU" in panel.toolTip()

    panel.set_metrics({})
    assert panel.cpu_value.text() == "-"
    assert panel.ram_value.text() == "-"
    assert panel.gpu_value.text() == "-"
    assert panel.disk_value.text() == "-"
    assert panel.network_value.text() == "-"
    assert "unavailable" in panel.toolTip().lower()


def test_dashboard_core_error_state(dashboard):
    dashboard._lm_connected = False
    dashboard._lm_checked = True
    dashboard._ha_state = "error"
    dashboard._mic_available = True
    dashboard._tts_available = True
    dashboard._ptt_error = False
    dashboard._update_status_cards()
    assert dashboard.core._forced_error is True
    assert dashboard.state_label.text() == "ERROR"
    assert dashboard.status_msg.text() == "SYSTEM ERROR"

    dashboard._lm_connected = True
    dashboard._update_status_cards()
    assert dashboard.core._forced_error is False


def test_dashboard_live_status_worker_applies_result(dashboard, tmp_path, monkeypatch):
    token = tmp_path / "ha_token"
    token.write_text("test-token")
    monkeypatch.setattr(
        "jarvis.config.load_settings",
        lambda: SimpleNamespace(
            llm_base_url="http://localhost:8888/v1",
            home_assistant_url="http://ha.local:8123",
            home_assistant_token_file=str(token),
        ),
    )
    monkeypatch.setattr(
        "requests.get",
        lambda *args, **kwargs: SimpleNamespace(status_code=200),
    )

    dashboard._lm_checked = False
    dashboard._lm_connected = False
    dashboard._ha_state = "unreachable"
    dashboard._live_status_worker()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and not dashboard._lm_checked:
        QApplication.processEvents()
        time.sleep(0.01)

    assert dashboard._lm_checked is True
    assert dashboard._lm_connected is True
    assert dashboard._ha_state == "connected"


def test_dashboard_status_cards_reflect_live_states(dashboard, monkeypatch):
    _state(monkeypatch, JarvisState.ASLEEP)
    _mark_ready(dashboard)
    assert dashboard.status_cards["microphone"]._status_text == "Bereit"
    assert dashboard.status_cards["ai"]._status_text == "Verbunden"
    assert dashboard.status_cards["speech"]._status_text == "Bereit"
    assert dashboard.status_cards["home_assistant"]._status_text == "Verbunden"

    _state(monkeypatch, JarvisState.THINKING)
    dashboard._update_status_cards()
    assert dashboard.status_cards["ai"]._status_text == "Verarbeitet"

    _state(monkeypatch, JarvisState.SPEAKING)
    dashboard._update_status_cards()
    assert dashboard.status_cards["speech"]._status_text == "Spricht"

    _state(monkeypatch, JarvisState.LISTENING)
    dashboard._update_status_cards()
    assert dashboard.status_cards["microphone"]._status_text == "Hört zu"

    dashboard.set_ptt_state("RECORDING")
    assert dashboard.status_cards["microphone"]._status_text == "Hört zu"
    _state(monkeypatch, JarvisState.ASLEEP)
    dashboard.set_ptt_state("IDLE")
    assert dashboard.status_cards["microphone"]._status_text == "Bereit"


def test_dashboard_error_states_are_short_and_coloured(dashboard, monkeypatch):
    _state(monkeypatch, JarvisState.ASLEEP)
    dashboard._lm_connected = False
    dashboard._ha_state = "error"
    dashboard._mic_available = False
    dashboard._tts_available = False
    dashboard._update_status_cards()

    assert dashboard.status_cards["ai"]._status_text == "Fehler"
    assert dashboard.status_cards["home_assistant"]._status_text == "Fehler"
    assert dashboard.status_cards["microphone"]._status_text == "Fehler"
    assert dashboard.status_cards["speech"]._status_text == "Fehler"

    dashboard._ha_state = "unreachable"
    dashboard._update_status_cards()
    assert dashboard.status_cards["home_assistant"]._status_text == "Getrennt"

    dashboard.set_stt_status(
        False, False, "vosk", "IDLE", "connection refused"
    )
    dashboard._update_status_cards()
    assert dashboard.status_cards["microphone"]._status_text == "Fehler"
    # Internal errors must never leak into the HUD.
    texts = " ".join(label.text() for label in dashboard.findChildren(QLabel))
    assert "connection refused" not in texts.lower()
    assert "vosk" not in texts.lower()


def test_dashboard_performance_panel_shows_dashes_then_updates(dashboard):
    panel = dashboard.performance_panel
    assert panel.answer_value.text() == "-"
    assert panel.note_label.text() == "No performance data yet"

    data = _completed_data(
        response_ms=1234,
        first_speech_ms=2345,
        total_response_ms=5678,
        total_request_ms=6789,
        first_visible_ms=1300,
        characters=42,
        words=7,
    )
    dashboard.update_performance(
        data,
        {
            "response_ms": 1000,
            "first_speech_ms": 2000,
            "total_response_ms": 4000,
            "total_request_ms": 5000,
        },
    )
    assert panel.answer_value.text() == "1.23 s"
    assert panel.first_word_value.text() == "2.35 s"
    assert panel.total_response_value.text() == "5.68 s"
    assert panel.total_request_value.text() == "6.79 s"
    assert panel.stt_value.text() == "80 ms"
    assert panel.llm_value.text() == "900 ms"
    assert panel.tts_value.text() == "30 ms"
    assert panel.playback_value.text() == "40 ms"
    assert "Avg last 20" in panel.avg_label.text()
    assert "1.00 s" in panel.avg_label.text()
    assert "4.00 s" in panel.avg_label.text()
    assert "Characters 42 · Words 7" in panel.counts_label.text()

    # Failed/cancelled requests must not produce false success timings.
    failed = _completed_data(
        request_id="failed-1",
        status="cancelled",
        response_ms=9999,
        first_speech_ms=9999,
        total_response_ms=9999,
        total_request_ms=9999,
    )
    dashboard.update_performance(failed, {})
    assert panel.answer_value.text() == "-"
    assert panel.first_word_value.text() == "-"
    assert panel.total_response_value.text() == "-"
    assert panel.total_request_value.text() == "-"
    assert "cancelled" in panel.note_label.text()


def test_dashboard_performance_polls_snapshot_file(dashboard, tmp_path):
    path = tmp_path / "perf.json"
    data = _completed_data(request_id="r1", response_ms=1111)
    path.write_text(json.dumps({
        "latest": data,
        "history": [data],
        "averages": {"response_ms": 1111, "total_response_ms": 2222},
    }), encoding="utf-8")

    dashboard._poll_performance()
    assert dashboard.performance_panel.answer_value.text() == "1.11 s"
    assert dashboard._last_performance_id == "r1"

    data2 = _completed_data(request_id="r2", response_ms=2222)
    path.write_text(json.dumps({
        "latest": data2,
        "history": [data2],
        "averages": {},
    }), encoding="utf-8")
    dashboard._poll_performance()
    assert dashboard.performance_panel.answer_value.text() == "2.22 s"
    assert dashboard._last_performance_id == "r2"


def test_dashboard_performance_details_withhold_non_completed(qapp, tmp_path):
    path = tmp_path / "perf.json"
    cancelled = _completed_data(
        request_id="cancelled-1",
        status="cancelled",
        response_ms=9999,
        first_speech_ms=9999,
        total_response_ms=9999,
        total_request_ms=9999,
    )
    path.write_text(json.dumps({
        "latest": cancelled,
        "history": [cancelled],
        "averages": {},
    }), encoding="utf-8")

    dialog = PerformanceDialog(path)
    try:
        assert "cancelled" in dialog.title_label.text()
        assert "withheld" in dialog.totals_label.text()
        assert dialog.history_table.item(0, 1).text() == "-"
        assert dialog.history_table.item(0, 4).text() == "-"
    finally:
        dialog.close()


def test_dashboard_speech_card_reports_error_without_mpg123(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(
        shutil, "which",
        lambda name: "/usr/bin/tool" if name != "mpg123" else None,
    )
    window = DashboardWindow(performance_path=tmp_path / "perf.json")
    try:
        assert window._tts_available is False
        window._lm_connected = True
        window._ha_state = "connected"
        window._mic_available = True
        window._update_status_cards()
        assert window.status_cards["speech"]._status_text == "Fehler"
    finally:
        window.close()


def test_dashboard_speech_card_ready_with_mpg123(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    window = DashboardWindow(performance_path=tmp_path / "perf.json")
    try:
        assert window._tts_available is True
        window._lm_connected = True
        window._ha_state = "connected"
        window._mic_available = True
        window._update_status_cards()
        assert window.status_cards["speech"]._status_text == "Bereit"
    finally:
        window.close()


def test_dashboard_refreshes_tts_availability(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(
        shutil, "which",
        lambda name: None if name == "mpg123" else f"/usr/bin/{name}",
    )
    window = DashboardWindow(performance_path=tmp_path / "perf.json")
    try:
        assert window._tts_available is False
        monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
        window._live_status_worker = lambda: None
        window._refresh_system_status()
        assert window._tts_available is True
    finally:
        window.close()


def test_dashboard_performance_details_shows_completed(qapp, tmp_path, dashboard):
    path = tmp_path / "perf.json"
    data = _completed_data(
        request_id="done-1",
        response_ms=1234,
        first_speech_ms=2345,
        total_response_ms=5678,
        total_request_ms=6789,
        first_visible_ms=1300,
        characters=42,
        words=7,
    )
    path.write_text(json.dumps({
        "latest": data,
        "history": [data],
        "averages": {"response_ms": 1000, "total_response_ms": 4000},
    }), encoding="utf-8")

    dialog = PerformanceDialog(path, dashboard)
    try:
        assert "completed" in dialog.title_label.text()
        assert "Total response: 5.68 s" in dialog.totals_label.text()
        assert dialog.components_table.rowCount() == 10
        assert dialog.history_table.rowCount() == 1
    finally:
        dialog.close()


def test_dashboard_core_is_responsive_and_visible(dashboard):
    dashboard.show()
    QApplication.processEvents()
    dashboard.resize(1000, 900)
    QApplication.processEvents()
    base_size = dashboard.core.size()
    assert base_size.width() >= 400
    assert dashboard.rect().contains(dashboard.core.geometry())

    dashboard.resize(1400, 1000)
    QApplication.processEvents()
    larger = dashboard.core.size()
    assert larger.width() > base_size.width()
    assert larger.height() > base_size.height()
    assert dashboard.rect().contains(dashboard.core.geometry())

    dashboard.resize(900, 820)
    QApplication.processEvents()
    smaller = dashboard.core.size()
    assert smaller.width() >= 400
    assert dashboard.rect().contains(dashboard.core.geometry())


def test_dashboard_shows_ptt_ready_when_daemon_online(dashboard, monkeypatch):
    dashboard._daemon_running = True
    dashboard._ptt_mode = "push_to_talk"
    _state(monkeypatch, JarvisState.ASLEEP)
    dashboard._poll_state()
    assert dashboard.state_label.text() == "IDLE"
    assert dashboard.status_label.text() == "● PTT READY"
    assert dashboard.status_msg.text() == "PTT READY"


def test_dashboard_shows_offline_without_daemon(dashboard, monkeypatch):
    dashboard._daemon_running = False
    _state(monkeypatch, JarvisState.ASLEEP)
    dashboard._poll_state()
    assert dashboard.status_label.text() == "● OFFLINE"


def test_dashboard_ptt_states_in_push_to_talk_mode(dashboard):
    dashboard._ptt_mode = "push_to_talk"
    expected = {
        "IDLE": "PTT: READY",
        "ACTIVATION_SOUND": "PTT: READY",
        "RECORDING": "PTT: LISTENING",
        "TRANSCRIBING": "PTT: TRANSCRIBING",
        "PROCESSING": "PTT: THINKING",
        "SPEAKING": "PTT: SPEAKING",
        "ERROR": "PTT: ERROR",
    }
    for state, label in expected.items():
        dashboard.set_ptt_state(state)
        assert dashboard.ptt_label.text() == label


def test_core_selection_previews_exist_for_every_theme():
    for name in CORE_THEMES:
        assert preview_path(name)