"""Dashboard V2 and core-selection smoke tests (offscreen Qt)."""

import os

from desktop_app.ai_core_widget import CORE_THEMES
from desktop_app.core_previews import preview_path
from desktop_app.dashboard_window import DashboardWindow


def test_dashboard_loads_with_seven_system_cards(qapp):
    dashboard = DashboardWindow(core_theme="plasma_violet")
    try:
        assert dashboard.core.core_theme == "plasma_violet"
        assert len(dashboard.system_cards) == 7
        dashboard._refresh_system_status()
        # Status cards must be populated from config/diagnostics (not placeholders
        # when the config is valid); exact values depend on the environment.
        assert all(card._value.text() for card in dashboard.system_cards.values())
    finally:
        dashboard.close()


def test_core_selection_previews_exist_for_every_theme(qapp):
    for name in CORE_THEMES:
        assert os.path.exists(preview_path(name))


def test_dashboard_shows_ptt_ready_when_daemon_online(qapp, monkeypatch):
    from types import SimpleNamespace
    from jarvis.activity import JarvisState, get_jarvis_state
    from desktop_app.dashboard_window import DashboardWindow

    dashboard = DashboardWindow(core_theme="classic_amber")
    try:
        dashboard._daemon_running = True
        dashboard._ptt_mode = "push_to_talk"
        monkeypatch.setattr(
            "jarvis.activity.get_jarvis_state",
            lambda: SimpleNamespace(state=JarvisState.ASLEEP),
        )
        dashboard._poll_state()
        assert dashboard.state_label.text() == "IDLE"
        assert dashboard.status_label.text() == "● PTT READY"
        assert dashboard.status_msg.text() == "PTT READY"
    finally:
        dashboard.close()


def test_dashboard_shows_offline_without_daemon(qapp, monkeypatch):
    from types import SimpleNamespace
    from jarvis.activity import JarvisState
    from desktop_app.dashboard_window import DashboardWindow

    dashboard = DashboardWindow(core_theme="classic_amber")
    try:
        dashboard._daemon_running = False
        monkeypatch.setattr(
            "jarvis.activity.get_jarvis_state",
            lambda: SimpleNamespace(state=JarvisState.ASLEEP),
        )
        dashboard._poll_state()
        assert dashboard.status_label.text() == "● OFFLINE"
    finally:
        dashboard.close()


def test_dashboard_ptt_states_in_push_to_talk_mode(qapp):
    from desktop_app.dashboard_window import DashboardWindow

    dashboard = DashboardWindow(core_theme="classic_amber")
    try:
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
    finally:
        dashboard.close()


def test_dashboard_shows_vosk_disconnection_error(qapp):
    from desktop_app.dashboard_window import DashboardWindow

    dashboard = DashboardWindow(core_theme="classic_amber")
    try:
        dashboard.set_stt_status(
            False, False, "vosk", "IDLE", "connection refused"
        )
        text = dashboard.system_cards["stt"]._value.text()
        assert "vosk" in text.lower()
        assert "Disconnected" in text
        assert "connection refused" in text
    finally:
        dashboard.close()
