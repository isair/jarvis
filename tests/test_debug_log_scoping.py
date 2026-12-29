"""Regression tests for the ``debug_log`` UnboundLocalError in startup.

The bug was caused by a function-local ``from jarvis.debug import debug_log``
inside ``JarvisSystemTray.__init__``. Python treats ``debug_log`` as local for
the whole method, so the final logging call failed whenever the HUD initialised
successfully (the local import in the except branch never ran).
"""

from __future__ import annotations

import ast
import inspect
import textwrap

import pytest
from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QMenu, QWidget

import desktop_app.app as app_mod
import desktop_app.dictation_history as dictation_history_module
import desktop_app.voice_hud_controller as voice_hud_module
import jarvis.dictation.history as dictation_history_engine


class _DummyWindow(QWidget):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def append_log(self, line):
        pass

    def set_tray_menu(self, menu):
        pass


class _DummyDictationHistory:
    pass


class _DummyHUDController:
    def __init__(self, overlay=None, enabled=True):
        self.overlay = overlay
        self.enabled = enabled

    def configure(self, screen=None, theme=None, size_percent=None):
        pass

    def handle_key_released(self):
        pass

    def handle_ptt_state(self, state):
        pass

    def handle_error(self, message=""):
        pass

    def set_enabled(self, enabled):
        pass

    def shutdown(self):
        pass


class _DummySoundPlayer:
    def play(self, name):
        return True


class _DummyThemeManager(QObject):
    theme_changed = pyqtSignal(object)
    core_theme_changed = pyqtSignal(object)

    def __init__(self):
        super().__init__()

    @classmethod
    def instance(cls, *args, **kwargs):
        return cls()


@pytest.fixture
def tray_init(monkeypatch, qapp):
    """Construct JarvisSystemTray with heavy windows/UI pieces stubbed out.

    The point is to reach the end of ``__init__`` (including the final
    ``debug_log("desktop app initialized")``) without starting a daemon or
    opening real windows.
    """
    monkeypatch.setattr(app_mod, "LogViewerWindow", _DummyWindow)
    monkeypatch.setattr(app_mod, "MemoryViewerWindow", _DummyWindow)
    monkeypatch.setattr(app_mod, "FaceWindow", _DummyWindow)
    monkeypatch.setattr(app_mod, "DashboardWindow", _DummyWindow)
    monkeypatch.setattr(app_mod, "EnergyCoreWindow", _DummyWindow)
    monkeypatch.setattr(
        dictation_history_module, "DictationHistoryWindow", _DummyWindow
    )
    monkeypatch.setattr(
        dictation_history_engine, "DictationHistory", _DummyDictationHistory
    )
    monkeypatch.setattr(app_mod, "SoundPlayer", _DummySoundPlayer)
    monkeypatch.setattr(voice_hud_module, "VoiceHUDController", _DummyHUDController)
    monkeypatch.setattr(app_mod, "ThemeManager", _DummyThemeManager)

    monkeypatch.setattr(
        app_mod.JarvisSystemTray,
        "cleanup_orphaned_processes",
        lambda self: None,
    )
    monkeypatch.setattr(
        app_mod.JarvisSystemTray, "_start_ptt_poll_timer", lambda self: None
    )
    monkeypatch.setattr(
        app_mod.JarvisSystemTray, "_refresh_ptt_mode", lambda self: None
    )
    monkeypatch.setattr(app_mod.JarvisSystemTray, "update_icon", lambda self: None)
    monkeypatch.setattr(
        app_mod.JarvisSystemTray, "check_daemon_status", lambda self: None
    )
    monkeypatch.setattr(
        app_mod.JarvisSystemTray,
        "check_for_updates",
        lambda self, *args, **kwargs: None,
    )

    def _fake_create_menu(self):
        self.menu = QMenu()

    monkeypatch.setattr(
        app_mod.JarvisSystemTray, "create_menu", _fake_create_menu
    )

    logged = []
    monkeypatch.setattr(
        app_mod,
        "debug_log",
        lambda message, tag="": logged.append((message, tag)),
    )
    return app_mod.JarvisSystemTray, logged


def test_system_tray_init_reaches_final_debug_log(tray_init):
    tray_cls, logged = tray_init

    tray = tray_cls()

    # The HUD stub initialised successfully, so the except branch that used to
    # contain the local import must not have run.
    assert tray._voice_hud is not None
    assert tray._voice_hud_enabled is True
    assert any(
        "desktop app initialized" in message for message, _tag in logged
    )


def test_hud_init_failure_does_not_break_tray_init(tray_init, monkeypatch):
    import desktop_app.voice_hud_ipc as ipc_module

    tray_cls, logged = tray_init

    class BoomOverlay:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setattr(ipc_module, "IPCOverlay", BoomOverlay)
    tray = tray_cls()

    assert tray._voice_hud is None
    assert tray._voice_hud_enabled is False
    assert any("Voice HUD initialisation failed: boom" in message
               for message, _tag in logged)
    assert any("desktop app initialized" in message for message, _tag in logged)


def test_jarvis_system_tray_does_not_bind_debug_log_locally():
    # Scan the whole class, not just __init__, so a similar shadowing
    # pattern in any method is caught.
    source = textwrap.dedent(inspect.getsource(app_mod.JarvisSystemTray))
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "jarvis.debug":
            for alias in node.names:
                if alias.name == "debug_log":
                    pytest.fail("local import of debug_log in __init__")
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "debug_log":
                    pytest.fail("local assignment of debug_log in __init__")
        if isinstance(node, ast.AnnAssign):
            target = node.target
            if isinstance(target, ast.Name) and target.id == "debug_log":
                pytest.fail("local annotation of debug_log in __init__")
        if isinstance(node, ast.arg) and node.arg == "debug_log":
            pytest.fail("debug_log parameter in __init__")