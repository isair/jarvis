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
