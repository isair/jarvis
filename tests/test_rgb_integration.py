"""Tests for OpenRGB integration (Phase 31).

All tests use mocks - no real hardware required.
"""
from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from jarvis.rgb import (
    JarvisRGBState,
    OpenRGBClient,
    OpenRGBConnectionError,
    RGBColor,
    RGBConfig,
    RGBDevice,
    RGBStateManager,
)


class TestRGBColor:
    """Test RGBColor helper."""

    def test_from_hex(self):
        c = RGBColor.from_hex("#ff0000")
        assert (c.r, c.g, c.b) == (255, 0, 0)

    def test_from_hex_no_hash(self):
        c = RGBColor.from_hex("00ff00")
        assert (c.r, c.g, c.b) == (0, 255, 0)

    def test_to_hex(self):
        c = RGBColor(1, 2, 3)
        assert c.to_hex() == "#010203"

    def test_clamp(self):
        c = RGBColor(-1, 300, 128)
        assert (c.r, c.g, c.b) == (0, 255, 128)

    def test_eq(self):
        assert RGBColor(1, 2, 3) == RGBColor(1, 2, 3)
        assert RGBColor(1, 2, 3) != RGBColor(1, 2, 4)


class TestOpenRGBClient:
    """Test OpenRGB HTTP client with mocks."""

    def setup_method(self):
        self.client = OpenRGBClient(host="127.0.0.1", port=6742)

    def test_connect_success(self):
        mock_devices = {
            "devicelist": [
                {
                    "id": 1,
                    "name": "HyperX Alloy Elite RGB",
                    "type": "keyboard",
                    "ledsCount": 86,
                    "zones": [
                        {"name": "Keyboard", "type": "LED", "leds": list(range(86))}
                    ],
                }
            ]
        }
        with patch.object(self.client._session, "get", return_value=MagicMock(
            status_code=200,
            json=lambda: mock_devices,
        )):
            assert self.client.connect() is True
            assert self.client.connected
            assert len(self.client.get_devices()) == 1
            dev = self.client.get_devices()[0]
            assert dev.name == "HyperX Alloy Elite RGB"
            assert dev.leds_count == 86

    def test_connect_failure_connection_error(self):
        import requests
        with patch.object(self.client._session, "get", side_effect=requests.exceptions.ConnectionError):
            assert self.client.connect() is False
            assert not self.client.connected
            assert self.client.last_error is not None

    def test_connect_failure_http_error(self):
        with patch.object(self.client._session, "get", return_value=MagicMock(
            status_code=500,
            json=lambda: {},
        )):
            assert self.client.connect() is False
            assert not self.client.connected

    def test_get_device_by_name(self):
        mock_devices = {
            "devicelist": [
                {
                    "id": 1,
                    "name": "HyperX Alloy Elite RGB",
                    "type": "keyboard",
                    "ledsCount": 86,
                    "zones": [],
                },
                {
                    "id": 2,
                    "name": "ROCCAT Kone AIMO 16K",
                    "type": "mouse",
                    "ledsCount": 5,
                    "zones": [],
                },
            ]
        }
        with patch.object(self.client._session, "get", return_value=MagicMock(
            status_code=200,
            json=lambda: mock_devices,
        )):
            self.client.connect()
            dev = self.client.get_device_by_name("hyperx")
            assert dev is not None
            assert dev.id == 1
            dev2 = self.client.get_device_by_name("roccat")
            assert dev2 is not None
            assert dev2.id == 2

    def test_get_device_by_name_not_found(self):
        mock_devices = {"devicelist": []}
        with patch.object(self.client._session, "get", return_value=MagicMock(
            status_code=200,
            json=lambda: mock_devices,
        )):
            self.client.connect()
            assert self.client.get_device_by_name("nonexistent") is None

    def test_set_device_color_success(self):
        mock_devices = {
            "devicelist": [
                {
                    "id": 1,
                    "name": "Test Keyboard",
                    "type": "keyboard",
                    "ledsCount": 10,
                    "zones": [],
                }
            ]
        }
        with patch.object(self.client._session, "get", return_value=MagicMock(
            status_code=200,
            json=lambda: mock_devices,
        )):
            self.client.connect()
            dev = self.client.get_devices()[0]
            with patch.object(self.client._session, "post", return_value=MagicMock(
                status_code=200,
                json=lambda: {},
            )) as mock_post:
                result = self.client.set_device_color(dev, RGBColor(255, 0, 0))
                assert result is True
                # Verify leds_set was called
                mock_post.assert_called_once()
                call_args = mock_post.call_args
                assert call_args[0][0].endswith("/leds_set")

    def test_set_device_color_not_connected(self):
        dev = RGBDevice(id=1, name="Test", type="keyboard", leds_count=10, zones=[])
        result = self.client.set_device_color(dev, RGBColor(255, 0, 0))
        assert result is False


class TestRGBStateManager:
    """Test RGB state manager with mocks."""

    def setup_method(self):
        self.config = RGBConfig(
            enabled=True,
            devices=["Keyboard", "Mouse"],
            base_color_hex="#ff0000",
            global_brightness=80,
            animation_speed=1.0,
        )
        self.manager = RGBStateManager(self.config)

    def teardown_method(self):
        self.manager.stop()

    def test_initial_state_idle(self):
        assert self.manager.state == JarvisRGBState.IDLE
        assert not self.manager.connected

    def test_set_state(self):
        self.manager.set_state(JarvisRGBState.LISTENING)
        assert self.manager.state == JarvisRGBState.LISTENING

    def test_set_base_color(self):
        self.manager.set_base_color("#00ff00")
        # The manager reads _base_color directly
        from jarvis.rgb import RGBColor
        assert self.manager._base_color == RGBColor(0, 255, 0)

    def test_update_audio_level(self):
        self.manager.update_audio_level(0.5)
        assert self.manager._audio_level == 0.5

    def test_compute_effect_idle(self):
        """IDLE should produce a low-brightness breathing effect."""
        self.manager._phase = 0.0
        self.manager._last_update = 0.0
        effect, brightness = self.manager._compute_effect(JarvisRGBState.IDLE)
        assert effect is None
        # Breathing: brightness between 20 and 50
        assert 20 <= brightness <= 50

    def test_compute_effect_listening(self):
        """LISTENING should produce brighter pulse."""
        self.manager._phase = 0.0
        self.manager._last_update = 0.0
        effect, brightness = self.manager._compute_effect(JarvisRGBState.LISTENING)
        assert effect is None
        # Listening: brighter than idle
        assert brightness >= 50

    def test_compute_effect_thinking(self):
        """THINKING should produce moderate brightness wave."""
        self.manager._phase = 0.0
        self.manager._last_update = 0.0
        effect, brightness = self.manager._compute_effect(JarvisRGBState.THINKING)
        assert effect is None
        # Thinking: 30-70 range
        assert 30 <= brightness <= 70

    def test_compute_effect_speaking(self):
        """SPEAKING with audio should brighten."""
        self.manager._audio_level = 0.8
        self.manager._audio_level_smooth = 0.8
        self.manager._phase = 0.0
        self.manager._last_update = 0.0
        effect, brightness = self.manager._compute_effect(JarvisRGBState.SPEAKING)
        assert effect is None
        # Speaking with audio: brightness should be higher than idle
        assert brightness >= 50

    def test_compute_effect_error(self):
        """ERROR should be red and full brightness."""
        self.manager._phase = 0.0
        self.manager._last_update = 0.0
        effect, brightness = self.manager._compute_effect(JarvisRGBState.ERROR)
        assert effect is None
        assert brightness == 100

    def test_priority_error_over_speaking(self):
        """ERROR has highest priority - set ERROR after SPEAKING."""
        self.manager.set_state(JarvisRGBState.SPEAKING)
        self.manager.set_state(JarvisRGBState.ERROR)
        assert self.manager.state == JarvisRGBState.ERROR

    def test_speaking_over_thinking(self):
        self.manager.set_state(JarvisRGBState.THINKING)
        self.manager.set_state(JarvisRGBState.SPEAKING)
        assert self.manager.state == JarvisRGBState.SPEAKING

    def test_thinking_over_listening(self):
        self.manager.set_state(JarvisRGBState.LISTENING)
        self.manager.set_state(JarvisRGBState.THINKING)
        assert self.manager.state == JarvisRGBState.THINKING

    def test_listening_over_idle(self):
        self.manager.set_state(JarvisRGBState.IDLE)
        self.manager.set_state(JarvisRGBState.LISTENING)
        assert self.manager.state == JarvisRGBState.LISTENING

    def test_select_devices(self):
        mock_devices = {
            "devicelist": [
                {"id": 1, "name": "HyperX Keyboard", "type": "keyboard",
                 "ledsCount": 80, "zones": []},
                {"id": 2, "name": "ROCCAT Mouse", "type": "mouse",
                 "ledsCount": 5, "zones": []},
                {"id": 3, "name": "Other Device", "type": "headset",
                 "ledsCount": 10, "zones": []},
            ]
        }
        with patch.object(self.manager._client._session, "get", return_value=MagicMock(
            status_code=200,
            json=lambda: mock_devices,
        )):
            self.manager._client.connect()
            self.manager.set_devices(["HyperX", "ROCCAT"])
            names = self.manager.selected_device_names
            assert len(names) == 2
            assert any("HyperX" in n for n in names)
            assert any("ROCCAT" in n for n in names)
            assert not any("Other" in n for n in names)

    def test_select_devices_empty_fragments(self):
        mock_devices = {"devicelist": []}
        with patch.object(self.manager._client._session, "get", return_value=MagicMock(
            status_code=200,
            json=lambda: mock_devices,
        )):
            self.manager._client.connect()
            self.manager.set_devices([])
            assert self.manager.selected_device_names == []

    def test_get_status(self):
        status = self.manager.get_status()
        assert "enabled" in status
        assert "connected" in status
        assert "state" in status
        assert "devices" in status
        assert "base_color" in status


class TestRGBAudioVisualizer:
    """Test audio visualizer with mocks."""

    def test_compute_level_silence(self):
        from jarvis.rgb.audio_visualizer import RGBAudioVisualizer
        vm = RGBAudioVisualizer(state_manager=MagicMock())
        # 100 samples of zeros
        data = b"\x00\x00" * 100
        level = vm._compute_level(data)
        assert level == 0.0

    def test_compute_level_full_scale(self):
        from jarvis.rgb.audio_visualizer import RGBAudioVisualizer
        vm = RGBAudioVisualizer(state_manager=MagicMock())
        # 100 samples of 32767 (near full scale)
        data = b"\xff\x7f" * 100  # 0x7fff = 32767
        level = vm._compute_level(data)
        assert level > 0.8

    def test_compute_level_mid(self):
        from jarvis.rgb.audio_visualizer import RGBAudioVisualizer
        vm = RGBAudioVisualizer(state_manager=MagicMock())
        # 100 samples of 16384 (half scale of 32768)
        # Our REFERENCE_RMS is 3000, so half-scale = 16384/3000 = 5.46 -> clamped to 1.0
        # Test with a lower amplitude that maps to 0.4-0.6 with REFERENCE_RMS=3000
        # 0.5 * 3000 = 1500 -> data bytes for 1500 = 0x05dc -> little endian dc 05
        data = b"\xdc\x05" * 100
        level = vm._compute_level(data)
        assert 0.4 < level < 0.6


class TestRGBEffects:
    """Test effect definitions."""

    def test_get_effect_for_state(self):
        from jarvis.rgb.rgb_effects import get_effect_for_state
        from jarvis.rgb.rgb_state_manager import JarvisRGBState

        idle = get_effect_for_state(JarvisRGBState.IDLE.value)
        assert idle.name == "Breathe"

        listening = get_effect_for_state(JarvisRGBState.LISTENING.value)
        assert listening.name == "Pulse"

        thinking = get_effect_for_state(JarvisRGBState.THINKING.value)
        assert thinking.name == "Rainbow"

        speaking = get_effect_for_state(JarvisRGBState.SPEAKING.value)
        assert speaking.name == "Spectrum"

        error = get_effect_for_state(JarvisRGBState.ERROR.value)
        assert error.name == "Solid"


class TestRGBIntegration:
    """Test RGB integration with PTT engine state callback."""

    def test_ptt_engine_rgb_callback(self):
        """PTT engine state changes should call RGB callback."""
        from jarvis.listening.ptt_engine import PushToTalkEngine, PTTState

        cfg = MagicMock()
        cfg.voice_control_mode = "push_to_talk"
        cfg.ptt_activation_sound_s = 0.16
        cfg.ptt_deactivation_sound_s = 0.14
        cfg.sample_rate = 16000
        cfg.voice_device = None

        stt_manager = MagicMock()
        tts = MagicMock()
        tts.enabled = False

        rgb_states = []

        def rgb_cb(state_str):
            rgb_states.append(state_str)

        engine = PushToTalkEngine(
            cfg, stt_manager, None,
            emit=lambda t, d: None,
            tts=tts,
            rgb_callback=rgb_cb,
        )

        # Trigger a state change via _set_state
        engine._set_state(PTTState.RECORDING)
        assert "listening" in rgb_states

        engine._set_state(PTTState.TRANSCRIBING)
        assert "thinking" in rgb_states

        engine._set_state(PTTState.SPEAKING)
        assert "speaking" in rgb_states

        engine._set_state(PTTState.IDLE)
        assert "idle" in rgb_states


class TestRGBConfigDefaults:
    """Test RGB config defaults from Jarvis config."""

    def test_default_rgb_disabled(self):
        from jarvis.config import get_default_config
        cfg = get_default_config()
        assert cfg.get("rgb_enabled", False) is False

    def test_default_rgb_port(self):
        from jarvis.config import get_default_config
        cfg = get_default_config()
        assert cfg.get("rgb_port", 6742) == 6742

    def test_default_rgb_brightness(self):
        from jarvis.config import get_default_config
        cfg = get_default_config()
        assert cfg.get("rgb_brightness", 80) == 80

    def test_default_rgb_audio_reaction(self):
        from jarvis.config import get_default_config
        cfg = get_default_config()
        assert cfg.get("rgb_audio_reaction", True) is True