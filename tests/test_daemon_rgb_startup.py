"""Tests for the Phase 31 daemon startup bugfix.

Regression: ``_run_daemon()`` raised ``UnboundLocalError`` for
``_rgb_audio_visualizer`` because the module-level name was read before
being assigned while not declared ``global``.  These tests exercise every
startup path (RGB disabled, OpenRGB unreachable, audio visualizer missing)
plus clean shutdown and ordering guarantees.
"""
from __future__ import annotations

import contextlib
import inspect
import socket
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, "src")

import jarvis.daemon as daemon_module
from jarvis.config import get_default_config
from jarvis.rgb.openrgb_lifecycle import OpenRGBServerManager
from jarvis.rgb.status import read_status


class _FakeSTTManager:
    """Minimal STTManager stand-in.

    The daemon checks ``isinstance(manager, STTManager)`` and recovers a
    missing global via ``STTManager.instance``, so the patch must be a real
    class with the same singleton hook.
    """

    _instance = None

    def __init__(self, cfg=None):
        self.cfg = cfg

    @classmethod
    def instance(cls, cfg=None):
        if cls._instance is None:
            cls._instance = cls(cfg)
        return cls._instance


def _make_cfg(**overrides):
    """Build a full config dict with RGB keys and safe defaults."""
    cfg = get_default_config()
    cfg.update({
        "rgb_enabled": False,
        "rgb_host": "127.0.0.1",
        "rgb_port": 6742,
        "rgb_devices": [],
        "rgb_brightness": 80,
        "rgb_animation_speed": 1.0,
        "rgb_audio_reaction": True,
        "rgb_test_mode": False,
        "rgb_base_color": "#ef4444",
        "tts_enabled": False,
        "use_stdin": True,
        "db_path": "/tmp/test_rgb_bugfix.db",
        "dialogue_memory_timeout": 300.0,
        "background_tasks_enabled": False,
        "mcps": {},
    })
    cfg.update(overrides)
    return cfg


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _port_open(port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def _listen(port: int) -> socket.socket:
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    sock.listen(5)
    return sock


def _run_daemon(cfg, *, manager_factory=None, visualizer_factory=None,
                tts_factory=None, lifecycle=None):
    """Run ``_run_daemon(smoke_test=True)`` with common dependencies mocked."""
    tts = tts_factory() if tts_factory is not None else MagicMock(enabled=False)
    if lifecycle is None:
        lifecycle = MagicMock()
        lifecycle.ensure_running.return_value.ready = True
        lifecycle.ensure_running.return_value.message = "ready"
    patches = [
        patch.object(daemon_module, "load_settings",
                     return_value=MagicMock(**cfg)),
        patch.object(daemon_module, "Database"),
        patch.object(daemon_module, "create_tts_engine", return_value=tts),
        patch.object(daemon_module, "STTManager", _FakeSTTManager),
        patch.object(daemon_module, "VoiceListener", MagicMock()),
        patch.object(daemon_module, "_install_signal_handlers"),
        patch.object(daemon_module, "request_stop"),
    ]
    if manager_factory is not None:
        patches.append(patch("jarvis.rgb.RGBStateManager", manager_factory))
    if visualizer_factory is not None:
        patches.append(patch("jarvis.rgb.RGBAudioVisualizer", visualizer_factory))
    patches.append(
        patch("jarvis.rgb.openrgb_lifecycle.OpenRGBServerManager",
              return_value=lifecycle)
    )

    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        daemon_module._run_daemon(smoke_test=True)
    return lifecycle


@pytest.fixture(autouse=True)
def _reset_rgb_globals():
    """Keep module-level daemon state isolated between tests."""
    daemon_module._stop_rgb_stack()
    daemon_module._global_rgb_manager = None
    daemon_module._openrgb_server_manager = None
    daemon_module._rgb_audio_visualizer = None
    daemon_module._global_ptt_engine = None
    daemon_module._global_stt_manager = None
    daemon_module._global_cfg = None
    daemon_module._last_ptt_init_error = None
    _FakeSTTManager._instance = None
    yield
    daemon_module._stop_rgb_stack()
    daemon_module._global_rgb_manager = None
    daemon_module._openrgb_server_manager = None
    daemon_module._rgb_audio_visualizer = None
    daemon_module._global_ptt_engine = None
    daemon_module._global_stt_manager = None
    daemon_module._global_cfg = None
    daemon_module._last_ptt_init_error = None
    _FakeSTTManager._instance = None


class TestDaemonRGBStartup:
    """Regression tests for the daemon startup UnboundLocalError."""

    def test_rgb_disabled_starts_cleanly_and_leaves_globals_none(self):
        """RGB disabled: daemon starts and never creates an RGB manager."""
        cfg = _make_cfg(rgb_enabled=False)
        manager_factory = MagicMock(side_effect=AssertionError("must not start"))

        _run_daemon(cfg, manager_factory=manager_factory)

        assert daemon_module._global_rgb_manager is None
        assert daemon_module._rgb_audio_visualizer is None
        manager_factory.assert_not_called()

    def test_rgb_enabled_openrgb_unreachable_does_not_crash(self):
        """RGB enabled but OpenRGB unreachable: daemon still starts."""
        cfg = _make_cfg(rgb_enabled=True, rgb_devices=["HyperX"])
        from jarvis.rgb.rgb_state_manager import RGBStateManager as RealRGBStateManager

        created = []

        def factory(*args, **kwargs):
            manager = RealRGBStateManager(*args, **kwargs)
            created.append(manager)
            return manager

        with patch("jarvis.rgb.OpenRGBClient.connect", return_value=False) as connect_mock:
            lifecycle = _run_daemon(
                cfg,
                manager_factory=factory,
                visualizer_factory=MagicMock(),
            )

        assert created, "RGB manager should be created"
        assert connect_mock.called
        assert lifecycle.ensure_running.called
        lifecycle.stop.assert_called_once()

    def test_audio_visualizer_unavailable_does_not_crash(self):
        """Audio visualizer start failure degrades RGB without aborting."""
        cfg = _make_cfg(rgb_enabled=True, rgb_devices=["Test"])

        with patch("jarvis.rgb.RGBAudioVisualizer.start",
                   side_effect=RuntimeError("Audio monitor unavailable")):
            _run_daemon(cfg)

        assert daemon_module._global_rgb_manager is None
        assert daemon_module._rgb_audio_visualizer is None

    def test_rgb_enabled_mock_manager_sets_tts_callbacks(self):
        """With RGB active, TTS playback callbacks are installed."""
        cfg = _make_cfg(rgb_enabled=True, rgb_devices=["Test"])
        mock_manager = MagicMock()
        mock_visualizer = MagicMock()
        mock_tts = MagicMock(enabled=False)

        lifecycle = _run_daemon(
            cfg,
            manager_factory=MagicMock(return_value=mock_manager),
            visualizer_factory=MagicMock(return_value=mock_visualizer),
            tts_factory=lambda: mock_tts,
        )

        mock_manager.start.assert_called_once()
        mock_visualizer.start.assert_called_once()
        mock_tts.set_playback_callbacks.assert_called_once()
        lifecycle.stop.assert_called_once()

    def test_rgb_disabled_skips_tts_callbacks(self):
        """With RGB disabled, TTS playback callbacks must not be installed."""
        cfg = _make_cfg(rgb_enabled=False)
        mock_tts = MagicMock(enabled=False)

        _run_daemon(cfg, tts_factory=lambda: mock_tts)

        mock_tts.set_playback_callbacks.assert_not_called()

    def test_clean_shutdown_stops_rgb_manager_and_visualizer(self):
        """Shutdown stops both RGB threads and the audio visualizer."""
        cfg = _make_cfg(rgb_enabled=True, rgb_devices=["Test"])
        mock_manager = MagicMock()
        mock_visualizer = MagicMock()

        _run_daemon(cfg, manager_factory=MagicMock(return_value=mock_manager),
                    visualizer_factory=MagicMock(return_value=mock_visualizer))

        mock_manager.stop.assert_called_once()
        mock_visualizer.stop.assert_called_once()

    def test_rgb_variables_declared_global_in_run_daemon(self):
        """RGB globals must be declared global in _run_daemon()."""
        source = inspect.getsource(daemon_module._run_daemon)
        assert "global _rgb_audio_visualizer" in source
        assert "global _global_rgb_manager" in source
        assert "global _openrgb_server_manager" in source

    def test_rgb_init_runs_before_tts_callbacks(self):
        """RGB initialisation must precede TTS audio callback wiring."""
        source = inspect.getsource(daemon_module._run_daemon)
        rgb_init_pos = source.find("# --- OpenRGB RGB integration")
        tts_cb_pos = source.find("# --- OpenRGB TTS audio integration")
        assert rgb_init_pos >= 0, "RGB init block not found"
        assert tts_cb_pos >= 0, "TTS audio integration block not found"
        assert rgb_init_pos < tts_cb_pos, \
            "RGB init must happen before TTS audio callbacks"

    def test_rgb_test_color_and_reconnect_handlers(self, monkeypatch):
        """Desktop-app RGB test color/reconnect commands reach the manager."""
        manager = MagicMock()
        manager.get_status.return_value = {
            "connected": True, "devices": ["HyperX Keyboard"],
        }
        monkeypatch.setattr(daemon_module, "_global_rgb_manager", manager)

        assert daemon_module.handle_rgb_test_color_stdin_line(
            "__RGB_TEST_COLOR__:#ff0000"
        ) is True
        manager.set_base_color.assert_called_once_with("#ff0000")

        assert daemon_module.handle_rgb_reconnect_stdin_line("__RGB_RECONNECT__") is True
        deadline = time.monotonic() + 2.0
        while not manager.reconnect.called and time.monotonic() < deadline:
            time.sleep(0.02)
        assert manager.reconnect.called

    def test_rgb_actions_when_disabled(self, monkeypatch):
        """Commands with RGB disabled return a clear failure, not a crash."""
        monkeypatch.setattr(daemon_module, "_global_rgb_manager", None)
        assert daemon_module.handle_rgb_test_color_stdin_line(
            "__RGB_TEST_COLOR__:#ff0000"
        ) is True
        assert daemon_module.handle_rgb_reconnect_stdin_line("__RGB_RECONNECT__") is True

    def test_settings_has_rgb_status_field(self):
        from desktop_app.settings_window import FIELD_METADATA

        field = next(fm for fm in FIELD_METADATA if fm.key == "rgb_status")
        assert field.field_type == "status"
        assert field.category == "features"

    def test_settings_status_widget_actions(self, qapp, tmp_path, monkeypatch):
        import desktop_app.settings_window as settings_window
        from PyQt6.QtWidgets import QComboBox, QPushButton

        monkeypatch.setattr(
            settings_window, "get_config_path", lambda: tmp_path / "config.json"
        )
        calls = []
        window = settings_window.SettingsWindow(rgb_actions={
            "test_color": lambda color: calls.append(("color", color)),
            "reconnect": lambda: calls.append(("reconnect",)),
        })
        try:
            container = window._widgets["rgb_status"]
            buttons = container.findChildren(QPushButton)
            test_button = next(b for b in buttons if b.text() == "Test Color")
            reconnect_button = next(
                b for b in buttons if b.text() == "Reconnect"
            )
            combo = container.findChildren(QComboBox)[0]
            test_button.click()
            assert ("color", "#ffa500") in calls
            reconnect_button.click()
            assert ("reconnect",) in calls
            assert combo.count() >= 4
        finally:
            window.close()


class TestDaemonOpenRGBLifecycle:
    def test_rgb_disabled_does_not_start_server(self):
        lifecycle = MagicMock()
        _run_daemon(_make_cfg(rgb_enabled=False), lifecycle=lifecycle)
        lifecycle.ensure_running.assert_not_called()
        lifecycle.stop.assert_not_called()

    def test_rgb_enabled_server_ready_before_manager_and_stopped_on_shutdown(self):
        events = []
        lifecycle = MagicMock()

        def ensure():
            events.append("ensure")
            return SimpleNamespace(ready=True, message="ready")

        lifecycle.ensure_running.side_effect = ensure
        manager = MagicMock()
        manager.start.side_effect = lambda: events.append("manager_start")
        visualizer = MagicMock()
        visualizer.start.side_effect = lambda: events.append("visualizer_start")

        _run_daemon(
            _make_cfg(rgb_enabled=True, rgb_devices=["Test"]),
            manager_factory=MagicMock(return_value=manager),
            visualizer_factory=MagicMock(return_value=visualizer),
            lifecycle=lifecycle,
        )

        assert events.index("ensure") < events.index("manager_start")
        assert events.index("manager_start") < events.index("visualizer_start")
        lifecycle.stop.assert_called_once()

    def test_rgb_server_failure_does_not_start_manager_or_block(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
        lifecycle = MagicMock()
        lifecycle.ensure_running.return_value.ready = False
        lifecycle.ensure_running.return_value.message = "flatpak not found"
        manager_factory = MagicMock(
            side_effect=AssertionError("must not start before server ready")
        )

        _run_daemon(
            _make_cfg(rgb_enabled=True, rgb_devices=["Test"]),
            manager_factory=manager_factory,
            lifecycle=lifecycle,
        )

        assert daemon_module._global_rgb_manager is None
        assert daemon_module._rgb_audio_visualizer is None
        lifecycle.stop.assert_called_once()
        status = read_status(tmp_path / "jarvis" / "rgb_status.json")
        assert status is not None
        assert status["enabled"] is True
        assert status["connected"] is False
        assert "flatpak not found" in status["last_error"]

    def test_daemon_starts_managed_server_and_stops_it(self, tmp_path, monkeypatch):
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
        port = _free_port()
        script = tmp_path / "fake_openrgb.py"
        script.write_text(
            "import socket\n"
            "import time\n"
            f"port = {port}\n"
            "sock = socket.socket()\n"
            "sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
            f"sock.bind(('127.0.0.1', port))\n"
            "sock.listen(5)\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )
        lifecycle = OpenRGBServerManager(
            port=port,
            command=[sys.executable, str(script)],
            timeout=5.0,
            log_path=tmp_path / "openrgb.log",
        )
        try:
            _run_daemon(
                _make_cfg(
                    rgb_enabled=True,
                    rgb_port=port,
                    rgb_devices=["Test"],
                ),
                manager_factory=MagicMock(),
                visualizer_factory=MagicMock(),
                lifecycle=lifecycle,
            )
            assert lifecycle.start_count == 1
            assert lifecycle.owns_server is False
            assert not _port_open(port)
        finally:
            if lifecycle.owns_server:
                lifecycle.stop()

    def test_daemon_does_not_stop_external_server(self, tmp_path, monkeypatch):
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
        port = _free_port()
        listener = _listen(port)
        lifecycle = OpenRGBServerManager(
            port=port,
            command=[sys.executable, "-c", "import time; time.sleep(60)"],
            timeout=1.0,
            log_path=tmp_path / "openrgb.log",
        )
        try:
            _run_daemon(
                _make_cfg(
                    rgb_enabled=True,
                    rgb_port=port,
                    rgb_devices=["Test"],
                ),
                manager_factory=MagicMock(),
                visualizer_factory=MagicMock(),
                lifecycle=lifecycle,
            )
            assert lifecycle.start_count == 0
            assert _port_open(port)
            assert lifecycle.stop() is False
        finally:
            listener.close()
            if lifecycle.owns_server:
                lifecycle.stop()

    def test_reconnect_starts_manager_after_server_ready(self, monkeypatch):
        """Manual reconnect can start the stack after a server-ready retry."""
        cfg = MagicMock(**_make_cfg(rgb_enabled=True, rgb_devices=["Test"]))
        monkeypatch.setattr(daemon_module, "_global_cfg", cfg)
        monkeypatch.setattr(daemon_module, "_global_rgb_manager", None)
        lifecycle = MagicMock()
        lifecycle.ensure_running.return_value.ready = True
        lifecycle.ensure_running.return_value.message = "ready"
        monkeypatch.setattr(daemon_module, "_openrgb_server_manager", lifecycle)
        components = MagicMock(return_value=True)
        install = MagicMock()
        monkeypatch.setattr(daemon_module, "_start_rgb_components", components)
        monkeypatch.setattr(daemon_module, "_install_rgb_tts_callbacks", install)

        assert daemon_module._ensure_rgb_manager_for_reconnect() is True
        lifecycle.ensure_running.assert_called_once()
        components.assert_called_once()
        install.assert_called_once()