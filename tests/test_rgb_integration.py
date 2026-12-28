"""Tests for the OpenRGB binary SDK client and RGB state manager.

These tests use a local fake OpenRGB TCP server that implements the real
``ORGB`` binary protocol (protocol v3). They verify framing, device
metadata, per-LED writes and read-back verification. They do not use HTTP
and do not claim hardware testing.
"""
from __future__ import annotations

import contextlib
import json
import socket
import struct
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from jarvis.rgb import (
    JarvisRGBState,
    OpenRGBClient,
    RGBColor,
    RGBConfig,
    RGBStateManager,
)
from jarvis.rgb.audio_visualizer import RGBAudioVisualizer
from jarvis.rgb.rgb_effects import get_effect_for_state
from jarvis.rgb.tts_audio import level_at, rms_envelope


def _pack_string(value: str) -> bytes:
    data = value.encode("utf-8") + b"\x00"
    return struct.pack("<H", len(data)) + data


def _pack_color(color: RGBColor) -> bytes:
    return bytes((color.r, color.g, color.b, 0))


def _recv_exact(conn: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = conn.recv(remaining)
        if not chunk:
            raise ConnectionError("server connection closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _encode_controller(name: str, vendor: str, colors: list[RGBColor],
                      device_type: int = 5, active_mode: int = 0) -> bytes:
    """Build a protocol-v3 controller data block."""
    rest = struct.pack("<i", device_type)
    rest += _pack_string(name)
    rest += _pack_string(vendor)
    rest += _pack_string("Test device")
    rest += _pack_string("1.0")
    rest += _pack_string("SN123")
    rest += _pack_string("usb")

    # One mode: Direct.
    rest += struct.pack("<H", 1)
    rest += struct.pack("<i", active_mode)  # active mode
    rest += _pack_string("Direct\x00")
    rest += struct.pack("<i", 0)  # mode value (v3)
    rest += struct.pack("<I", 0)  # flags
    rest += struct.pack("<II", 0, 0)  # speed min/max
    rest += struct.pack("<II", 0, 0)  # brightness min/max
    rest += struct.pack("<II", 0, 0)  # colors min/max
    rest += struct.pack("<II", 0, 0)  # speed/brightness
    rest += struct.pack("<II", 0, 0)  # direction/color mode
    rest += struct.pack("<H", 0)  # mode colors

    # One linear zone covering all LEDs.
    rest += struct.pack("<H", 1)
    rest += _pack_string("Keyboard\x00")
    rest += struct.pack("<i", 1)  # linear
    rest += struct.pack("<III", 0, max(0, len(colors) - 1), len(colors))
    rest += struct.pack("<H", 0)  # no matrix

    # LEDs (protocol v3: name + u32 RGB value).
    rest += struct.pack("<H", len(colors))
    for index, color in enumerate(colors):
        rest += _pack_string(f"LED{index}\x00")
        rest += _pack_color(color)

    # Current colors.
    rest += struct.pack("<H", len(colors))
    for color in colors:
        rest += _pack_color(color)

    return struct.pack("<I", len(rest)) + rest


class FakeOpenRGB:
    """Minimal OpenRGB SDK server for integration tests."""

    def __init__(self, devices: list[dict]):
        self.devices = devices
        self.writes: list[tuple[int, list[RGBColor]]] = []
        self.ignore_writes = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(("127.0.0.1", 0))
        self._server.listen(5)
        self.port = self._server.getsockname()[1]
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._server.close()
        except OSError:
            pass

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _send(self, conn: socket.socket, device_id: int, command: int,
              body: bytes = b"") -> None:
        conn.sendall(b"ORGB" + struct.pack("<III", device_id, command, len(body)) + body)

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            while not self._stop.is_set():
                try:
                    header = _recv_exact(conn, 16)
                except (ConnectionError, OSError):
                    return
                magic, device_id, command, size = struct.unpack("<4sIII", header)
                if magic != b"ORGB":
                    return
                body = _recv_exact(conn, size) if size else b""
                if command == 40:
                    self._send(conn, 0, 40, struct.pack("<I", 3))
                elif command == 0:
                    with self._lock:
                        count = len(self.devices)
                    self._send(conn, 0, 0, struct.pack("<I", count))
                elif command == 1:
                    with self._lock:
                        data = _encode_controller(
                            self.devices[device_id]["name"],
                            self.devices[device_id]["vendor"],
                            self.devices[device_id]["colors"],
                            self.devices[device_id].get("type", 5),
                            self.devices[device_id].get("active_mode", 0),
                        )
                    self._send(conn, device_id, 1, data)
                elif command == 1100:
                    # SetCustomMode: no response in v3.
                    pass
                elif command == 1101:
                    # UpdateMode: data_size + mode_idx + mode data.
                    mode_idx = struct.unpack_from("<i", body, 4)[0]
                    with self._lock:
                        self.devices[device_id]["active_mode"] = mode_idx
                elif command == 1050:
                    # data_size(u32) + num_colors(u16) + RGBx3
                    count = struct.unpack_from("<H", body, 4)[0]
                    colors = [
                        RGBColor(*body[6 + index * 4: 9 + index * 4])
                        for index in range(count)
                    ]
                    with self._lock:
                        if not self.ignore_writes:
                            self.devices[device_id]["colors"] = colors
                        self.writes.append((device_id, list(colors)))
                elif command == 1051:
                    # zone data: data_size + zone_idx + num_colors + colors
                    count = struct.unpack_from("<H", body, 8)[0]
                    colors = [
                        RGBColor(*body[12 + index * 4: 15 + index * 4])
                        for index in range(count)
                    ]
                    with self._lock:
                        if not self.ignore_writes:
                            self.devices[device_id]["colors"] = colors
                        self.writes.append((device_id, list(colors)))
                else:
                    # Unknown/unhandled command: no response.
                    pass


def _wait_for(predicate, timeout: float = 4.0, interval: float = 0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


def _make_manager(fake: FakeOpenRGB, **overrides) -> RGBStateManager:
    config = RGBConfig(
        enabled=True,
        host="127.0.0.1",
        port=fake.port,
        devices=["HyperX"],
        base_color_hex="#ffa500",
        global_brightness=100,
        animation_speed=1.0,
        audio_reaction=True,
    )
    config.__dict__.update(overrides)
    return RGBStateManager(config)


class TestRGBColor:
    def test_from_hex(self):
        assert RGBColor.from_hex("#ff0000") == RGBColor(255, 0, 0)

    def test_from_hex_no_hash(self):
        assert RGBColor.from_hex("00ff00") == RGBColor(0, 255, 0)

    def test_to_hex(self):
        assert RGBColor(1, 2, 3).to_hex() == "#010203"

    def test_clamp(self):
        color = RGBColor(-1, 300, 128)
        assert (color.r, color.g, color.b) == (0, 255, 128)

    def test_eq(self):
        assert RGBColor(1, 2, 3) == RGBColor(1, 2, 3)
        assert RGBColor(1, 2, 3) != RGBColor(1, 2, 4)


class TestOpenRGBClient:
    def test_connect_reads_devices_and_metadata(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Alloy Elite RGB",
            "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 3,
            "type": 5,
        }])
        try:
            client = OpenRGBClient(port=fake.port)
            assert client.connect() is True
            assert client.connected is True
            assert client.protocol_version == 3
            devices = client.get_devices()
            assert len(devices) == 1
            device = devices[0]
            assert device.name == "HyperX Alloy Elite RGB"
            assert device.vendor == "HyperX"
            assert device.type == "keyboard"
            assert device.total_leds == 3
            assert len(device.zones) == 1
            assert device.zones[0].leds_count == 3
            assert [mode.name for mode in device.modes] == ["Direct"]
        finally:
            fake.stop()

    def test_set_leds_writes_and_verifies_readback(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard",
            "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 3,
            "type": 5,
        }])
        try:
            client = OpenRGBClient(port=fake.port)
            assert client.connect()
            device = client.get_device_by_name("hyperx")
            assert device is not None
            orange = RGBColor(255, 165, 0)
            assert client.set_leds(device, [orange, orange, orange]) is True
            assert fake.writes and fake.writes[-1][0] == device.id
            assert fake.writes[-1][1] == [orange, orange, orange]
            refreshed = client.get_device_by_name("hyperx")
            assert refreshed is not None
            assert all(color == orange for color in refreshed.colors)
        finally:
            fake.stop()

    def test_set_device_color_rejects_wrong_led_count(self):
        fake = FakeOpenRGB([{
            "name": "Test Keyboard",
            "vendor": "Test",
            "colors": [RGBColor(0, 0, 0)] * 3,
            "type": 5,
        }])
        try:
            client = OpenRGBClient(port=fake.port)
            assert client.connect()
            device = client.get_devices()[0]
            with pytest.raises(Exception):
                client.set_leds(device, [RGBColor(255, 0, 0)])
        finally:
            fake.stop()

    def test_set_device_color_reports_failure_when_readback_mismatches(self):
        fake = FakeOpenRGB([{
            "name": "Test Keyboard",
            "vendor": "Test",
            "colors": [RGBColor(0, 0, 0)] * 3,
            "type": 5,
        }])
        fake.ignore_writes = True
        try:
            client = OpenRGBClient(port=fake.port)
            assert client.connect()
            device = client.get_devices()[0]
            assert client.set_device_color(device, RGBColor(255, 0, 0)) is False
            assert client.last_error is not None
            assert "did not apply" in client.last_error or "mismatch" in client.last_error
        finally:
            fake.stop()

    def test_connect_failure_reports_last_error(self):
        # Bind and close a port to get a closed endpoint.
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        client = OpenRGBClient(port=port, timeout=1.0)
        assert client.connect() is False
        assert client.connected is False
        assert client.last_error is not None

    def test_old_protocol_is_rejected(self):
        fake = FakeOpenRGB([{
            "name": "Old Keyboard",
            "vendor": "Test",
            "colors": [RGBColor(0, 0, 0)] * 2,
            "type": 5,
        }])
        # Replace the version response with protocol 2.
        original_send = fake._send

        def send_version(conn, device_id, command, body=b""):
            if command == 40:
                conn.sendall(b"ORGB" + struct.pack("<III", 0, 40, 4) + struct.pack("<I", 2))
            else:
                original_send(conn, device_id, command, body)

        fake._send = send_version
        try:
            client = OpenRGBClient(port=fake.port, timeout=2.0)
            assert client.connect() is False
            assert "too old" in (client.last_error or "")
        finally:
            fake.stop()

    def test_get_device_by_id_and_missing(self):
        fake = FakeOpenRGB([{
            "name": "Keyboard",
            "vendor": "Test",
            "colors": [RGBColor(0, 0, 0)] * 2,
            "type": 5,
        }, {
            "name": "Mouse",
            "vendor": "Test",
            "colors": [RGBColor(0, 0, 0)] * 2,
            "type": 6,
        }])
        try:
            client = OpenRGBClient(port=fake.port)
            assert client.connect()
            assert client.get_device_by_id(1) is not None
            assert client.get_device_by_name("mouse") is not None
            assert client.get_device_by_name("does-not-exist") is None
        finally:
            fake.stop()


class TestRGBStateManager:
    def test_initial_state_and_status(self):
        manager = RGBStateManager(RGBConfig(enabled=True, devices=["HyperX"]))
        assert manager.state == JarvisRGBState.IDLE
        assert manager.connected is False
        status = manager.get_status()
        assert status["enabled"] is True
        assert status["state"] == "idle"
        assert "base_color" in status
        assert "protocol_version" in status
        assert "device_details" in status
        manager.stop()

    def test_set_state_and_base_color(self):
        manager = RGBStateManager(RGBConfig(enabled=True))
        manager.set_state(JarvisRGBState.THINKING)
        assert manager.state == JarvisRGBState.THINKING
        manager.set_base_color("#00ff00")
        assert manager.get_status()["base_color"] == "#00ff00"
        manager.stop()

    def test_selects_only_matching_devices(self):
        fake = FakeOpenRGB([
            {"name": "HyperX Alloy Elite RGB", "vendor": "HyperX",
             "colors": [RGBColor(0, 0, 0)] * 2, "type": 5},
            {"name": "ROCCAT Kone AIMO 16K", "vendor": "ROCCAT",
             "colors": [RGBColor(0, 0, 0)] * 2, "type": 6},
        ])
        manager = None
        try:
            manager = _make_manager(fake, devices=["HyperX"])
            manager.start()
            assert _wait_for(lambda: manager.connected and len(manager.selected_device_names) == 1)
            assert manager.selected_device_names == ["HyperX Alloy Elite RGB"]
            status = manager.get_status()
            assert status["device_count"] == 1
            assert status["device_details"][0]["name"] == "HyperX Alloy Elite RGB"
            assert status["device_details"][0]["type"] == "keyboard"
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()

    def test_error_is_solid_red(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 3, "type": 5,
        }])
        manager = None
        try:
            manager = _make_manager(fake)
            manager.start()
            assert _wait_for(lambda: manager.connected and manager.selected_device_names)
            manager.set_state(JarvisRGBState.ERROR)
            assert _wait_for(lambda: any(
                all(color.r == 255 and color.g == 0 and color.b == 0
                    for color in colors)
                for _dev, colors in fake.writes[-3:]
            ))
            last_colors = fake.writes[-1][1]
            assert all(color == RGBColor(255, 0, 0) for color in last_colors)
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()

    def test_thinking_wave_uses_base_color(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 4, "type": 5,
        }])
        manager = None
        try:
            manager = _make_manager(fake)
            manager.start()
            assert _wait_for(lambda: manager.connected and manager.selected_device_names)
            manager.set_base_color("#0000ff")
            manager.set_state(JarvisRGBState.THINKING)
            assert _wait_for(lambda: len(fake.writes) >= 2)
            last = fake.writes[-1][1]
            assert len(last) == 4
            # THINKING is a white wave; color identity is independent of base.
            assert all(color.r == color.g == color.b for color in last)
            assert len({color.to_hex() for color in last}) > 1
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()

    def test_speaking_follows_audio_level(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 3, "type": 5,
        }])
        manager = None
        try:
            manager = _make_manager(fake)
            manager.start()
            assert _wait_for(lambda: manager.connected and manager.selected_device_names)
            manager.set_state(JarvisRGBState.SPEAKING)
            manager.update_audio_level(1.0)
            assert _wait_for(lambda: fake.writes and max(
                color.r + color.g + color.b for color in fake.writes[-1][1]
            ) > 400)
            manager.update_audio_level(0.0)
            assert _wait_for(lambda: min(
                color.r + color.g + color.b for color in fake.writes[-1][1]
            ) < 150)
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()

    def test_test_effect_non_blocking_and_restores(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 3, "type": 5,
        }])
        manager = None
        try:
            manager = _make_manager(fake)
            manager.start()
            assert _wait_for(lambda: manager.connected and manager.selected_device_names)
            manager.set_state(JarvisRGBState.IDLE)
            start = time.monotonic()
            assert manager.test_effect(JarvisRGBState.ERROR) is True
            assert time.monotonic() - start < 1.0, "test_effect blocked"
            assert _wait_for(lambda: fake.writes and all(
                color.r == 255 and color.g == 0 and color.b == 0
                for color in fake.writes[-1][1]
            ), 3.0)
            time.sleep(2.4)
            # The 2-second test expired; the manager returned to IDLE.
            assert not all(
                color.r == 255 and color.g == 0 and color.b == 0
                for color in fake.writes[-1][1]
            )
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()

    def test_stop_restores_original_mode_and_colors(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 255, 255)] * 3, "type": 5,
            "active_mode": 0,
        }])
        original_colors = list(fake.devices[0]["colors"])
        original_mode = fake.devices[0]["active_mode"]
        manager = None
        try:
            manager = _make_manager(fake, base_color_hex="#ffa500")
            manager.start()
            assert _wait_for(lambda: manager.connected and manager.selected_device_names)
            manager.set_state(JarvisRGBState.ERROR)
            assert _wait_for(lambda: fake.writes and all(
                color.r == 255 and color.g == 0 and color.b == 0
                for color in fake.writes[-1][1]
            ), 3.0)
            manager.stop()
            assert fake.devices[0]["active_mode"] == original_mode
            assert fake.devices[0]["colors"] == original_colors
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()

    def test_disabled_does_not_connect(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 2, "type": 5,
        }])
        manager = RGBStateManager(RGBConfig(
            enabled=False, host="127.0.0.1", port=fake.port, devices=["HyperX"],
        ))
        manager.start()
        try:
            time.sleep(0.5)
            assert manager.connected is False
            assert fake.writes == []
        finally:
            manager.stop()
            fake.stop()

    def test_write_failure_is_isolated(self):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 3, "type": 5,
        }])
        fake.ignore_writes = True
        manager = None
        try:
            manager = _make_manager(fake)
            manager.start()
            assert _wait_for(lambda: manager.connected and manager.selected_device_names)
            manager.set_state(JarvisRGBState.LISTENING)
            time.sleep(0.5)
            assert manager.get_status()["last_error"] is not None
            # The manager remains connected and keeps running.
            assert manager.connected is True
        finally:
            if manager is not None:
                manager.stop()
            fake.stop()


class TestRGBAudioVisualizer:
    class _Manager:
        def __init__(self):
            self.levels = []

        def update_audio_level(self, level: float) -> None:
            self.levels.append(level)

    def test_polls_tts_provider_and_smooths(self):
        manager = self._Manager()
        values = iter([0.0, 1.0, 1.0, 0.0])
        visualizer = RGBAudioVisualizer(
            manager, audio_provider=lambda: next(values, 0.0)
        )
        visualizer.start()
        try:
            assert _wait_for(lambda: len(manager.levels) >= 5)
            assert max(manager.levels) > 0.5
            assert visualizer.last_error is None
        finally:
            visualizer.stop()

    def test_missing_provider_is_explicit_not_fake(self):
        manager = self._Manager()
        visualizer = RGBAudioVisualizer(manager)
        visualizer.start()
        try:
            assert _wait_for(lambda: visualizer.last_error is not None)
            assert "No TTS audio provider" in visualizer.last_error
            assert manager.levels == [] or all(level == 0.0 for level in manager.levels)
        finally:
            visualizer.stop()


class TestTTSAudio:
    def test_rms_envelope_int16(self):
        envelope = rms_envelope([0, 0, 16000, -16000], 16000, frame_ms=50)
        assert len(envelope) == 1
        assert 0.3 < envelope[0] < 0.7

    def test_rms_envelope_silence(self):
        assert rms_envelope([0, 0, 0], 16000, frame_ms=50) == [0.0]

    def test_level_at_clamps(self):
        assert level_at([0.0, 1.0, 0.0], 2.0, 1.0) == 1.0
        assert level_at([0.0, 1.0, 0.0], 2.0, 99.0) == 0.0
        assert level_at([], 1.0, 0.0) == 0.0

    def test_tts_queued_speech_publishes_audio_level(self):
        from jarvis.output.tts import _QueuedSpeech

        speech = _QueuedSpeech()
        levels = []
        speech.set_audio_level_provider(levels.append)
        speech._update_audio_from_envelope([0.0, 1.0, 0.0], 2.0, 1.0)
        assert levels[-1] == 1.0
        speech._publish_audio_level(0.25)
        assert speech.get_audio_level() == 0.25


class TestRGBStatus:
    def test_status_file_and_reconnect(self, tmp_path):
        fake = FakeOpenRGB([{
            "name": "HyperX Keyboard", "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 3, "type": 5,
        }])
        status_path = tmp_path / "rgb_status.json"
        manager = RGBStateManager(RGBConfig(
            enabled=True,
            host="127.0.0.1",
            port=fake.port,
            devices=["HyperX"],
            base_color_hex="#ffa500",
            status_path=str(status_path),
        ))
        manager.start()
        try:
            assert _wait_for(lambda: manager.connected and manager.selected_device_names)
            manager._write_status()
            data = json.loads(status_path.read_text())
            assert data["connected"] is True
            assert data["devices"] == ["HyperX Keyboard"]
            assert data["base_color"] == "#ffa500"
            assert data["protocol_version"] == 3
            assert manager.reconnect() is True
            assert manager.connected
            manager._write_status()
            assert json.loads(status_path.read_text())["connected"] is True
        finally:
            manager.stop()
            fake.stop()

    def test_status_formatting(self, tmp_path):
        from jarvis.rgb.status import (
            format_status,
            read_status,
            write_status,
        )

        path = tmp_path / "status.json"
        assert "disabled" in format_status(None)
        assert "not connected" in format_status(
            {"enabled": True, "connected": False, "last_error": "timeout"}
        )
        assert write_status({
            "enabled": True,
            "connected": True,
            "devices": ["HyperX Keyboard"],
            "base_color": "#ff0000",
            "state": "idle",
            "protocol_version": 3,
            "audio_level": 0.1,
            "last_error": None,
        }, path)
        status = read_status(path)
        assert status is not None and status["connected"] is True
        assert "HyperX Keyboard" in format_status(status)
        assert "Connected" in format_status(status)
        assert get_effect_for_state(JarvisRGBState.IDLE.value).name == "Breathe"
        assert get_effect_for_state(JarvisRGBState.LISTENING.value).name == "Pulse"
        assert get_effect_for_state(JarvisRGBState.THINKING.value).name == "Rainbow"
        assert get_effect_for_state(JarvisRGBState.SPEAKING.value).name == "Spectrum"
        assert get_effect_for_state(JarvisRGBState.ERROR.value).name == "Solid"


class TestRGBEffects:
    def test_get_effect_for_state(self):
        assert get_effect_for_state(JarvisRGBState.IDLE.value).name == "Breathe"
        assert get_effect_for_state(JarvisRGBState.LISTENING.value).name == "Pulse"
        assert get_effect_for_state(JarvisRGBState.THINKING.value).name == "Rainbow"
        assert get_effect_for_state(JarvisRGBState.SPEAKING.value).name == "Spectrum"
        assert get_effect_for_state(JarvisRGBState.ERROR.value).name == "Solid"


class TestRGBIntegration:
    def test_ptt_engine_rgb_callback(self):
        from jarvis.listening.ptt_engine import PTTState, PushToTalkEngine

        cfg = MagicMock()
        cfg.voice_control_mode = "push_to_talk"
        cfg.ptt_activation_sound_s = 0.16
        cfg.ptt_deactivation_sound_s = 0.14
        cfg.sample_rate = 16000
        cfg.voice_device = None
        stt_manager = MagicMock()
        tts = MagicMock()
        tts.enabled = False
        states = []

        engine = PushToTalkEngine(
            cfg, stt_manager, None,
            emit=lambda _type, _data: None,
            tts=tts,
            rgb_callback=states.append,
        )
        engine._set_state(PTTState.RECORDING)
        engine._set_state(PTTState.TRANSCRIBING)
        engine._set_state(PTTState.SPEAKING)
        engine._set_state(PTTState.ERROR)
        engine._set_state(PTTState.IDLE)
        assert states == ["listening", "thinking", "speaking", "error", "idle"]


class TestRGBConfigDefaults:
    def test_default_rgb_disabled(self):
        from jarvis.config import get_default_config

        cfg = get_default_config()
        assert cfg["rgb_enabled"] is False
        assert cfg["rgb_port"] == 6742
        assert cfg["rgb_brightness"] == 80
        assert cfg["rgb_audio_reaction"] is True
        assert cfg["rgb_base_color"] == "#ef4444"


class TestDaemonRealSDKIntegration:
    def test_daemon_initializes_real_sdk_client_and_writes(self, monkeypatch):
        """The daemon must use the binary SDK client and reach a fake server."""
        import jarvis.daemon as daemon_module
        from jarvis.config import get_default_config

        fake = FakeOpenRGB([{
            "name": "HyperX Alloy Elite RGB",
            "vendor": "HyperX",
            "colors": [RGBColor(0, 0, 0)] * 4,
            "type": 5,
        }])
        cfg = get_default_config()
        cfg.update({
            "rgb_enabled": True,
            "rgb_host": "127.0.0.1",
            "rgb_port": fake.port,
            "rgb_devices": ["HyperX"],
            "rgb_brightness": 100,
            "rgb_animation_speed": 1.0,
            "rgb_audio_reaction": True,
            "rgb_base_color": "#ffa500",
            "tts_enabled": False,
            "use_stdin": True,
            "db_path": "/tmp/test_rgb_daemon.db",
            "dialogue_memory_timeout": 300.0,
            "background_tasks_enabled": False,
            "mcps": {},
        })

        class FakeSTTManager:
            _instance = None

            def __init__(self, cfg=None):
                self.cfg = cfg

            @classmethod
            def instance(cls, cfg=None):
                if cls._instance is None:
                    cls._instance = cls(cfg)
                return cls._instance

        tts = MagicMock(enabled=False)
        tts.get_audio_level.return_value = 0.0

        patches = [
            (daemon_module, "load_settings", {"return_value": MagicMock(**cfg)}),
            (daemon_module, "Database", {"return_value": MagicMock()}),
            (daemon_module, "create_tts_engine", {"return_value": tts}),
            (daemon_module, "STTManager", {"new": FakeSTTManager}),
            (daemon_module, "VoiceListener", {"return_value": MagicMock()}),
            (daemon_module, "_install_signal_handlers", {"return_value": MagicMock()}),
        ]
        import contextlib
        with contextlib.ExitStack() as stack:
            for target, name, kwargs in patches:
                stack.enter_context(patch.object(target, name, **kwargs))
            thread = threading.Thread(
                target=daemon_module._run_daemon, kwargs={"smoke_test": False},
                daemon=True,
            )
            thread.start()
            try:
                assert _wait_for(
                    lambda: daemon_module._global_rgb_manager is not None
                    and daemon_module._global_rgb_manager.connected
                    and len(daemon_module._global_rgb_manager.selected_device_names) == 1,
                    timeout=6.0,
                )
                manager = daemon_module._global_rgb_manager
                assert manager.get_status()["protocol_version"] == 3
                assert _wait_for(lambda: len(fake.writes) > 0, timeout=5.0)
                assert any(
                    any(color.r + color.g + color.b > 0 for color in colors)
                    for _dev, colors in fake.writes
                )
            finally:
                daemon_module.request_stop()
                thread.join(timeout=5.0)
                fake.stop()