"""Central RGB state manager for Jarvis peripheral lighting.

Synchronizes LED colors/effects across devices with the Jarvis AI core
color. Runs in a background thread with a separate update rate. Never
blocks the GUI, audio, or PTT threads.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .openrgb_controller import (
    OpenRGBClient,
    OpenRGBConnectionError,
    RGBColor,
    RGBDevice,
    RGBZone,
)

logger = logging.getLogger(__name__)


class JarvisRGBState(Enum):
    """RGB effect states, mapped from Jarvis activity states."""

    IDLE = "idle"              # Breathing effect
    LISTENING = "listening"    # PTT hold - fast energy pulse
    THINKING = "thinking"      # Slow wave effect
    SPEAKING = "speaking"      # Audio visualizer (RMS-driven)
    ERROR = "error"            # Highest priority - solid/error color


# Priority: ERROR > SPEAKING > THINKING > LISTENING > IDLE
_STATE_PRIORITY = {
    JarvisRGBState.IDLE: 0,
    JarvisRGBState.LISTENING: 1,
    JarvisRGBState.THINKING: 2,
    JarvisRGBState.SPEAKING: 3,
    JarvisRGBState.ERROR: 4,
}


@dataclass
class RGBConfig:
    """RGB configuration."""

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 6742
    devices: list[str] = field(default_factory=list)  # name fragments to select
    base_color_hex: str = "#ef4444"  # Jarvis Core Crimson default
    global_brightness: int = 80  # 0-100
    animation_speed: float = 1.0  # 0.5 = slow, 2.0 = fast
    audio_reaction: bool = True
    test_mode: bool = False


@dataclass
class RGBEffectConfig:
    """Configuration for a specific effect."""

    name: str = "Direct"
    duration: int = 0  # ms, 0 = infinite
    speed: int = 100
    intensity: int = 100
    palette: list[RGBColor] = field(default_factory=list)


class RGBStateManager:
    """Manages RGB state and applies effects to devices.

    Runs update loop in background thread at ~30 FPS. Never blocks caller.
    Only selected devices are controlled; other devices untouched.
    """

    def __init__(self, config: Optional[RGBConfig] = None):
        self.config = config or RGBConfig()
        self._client = OpenRGBClient(
            host=self.config.host,
            port=self.config.port,
        )
        self._state = JarvisRGBState.IDLE
        self._state_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._connected = False
        self._selected_devices: list[RGBDevice] = []
        self._device_zones: dict[int, list[RGBZone]] = {}
        self._base_color = RGBColor.from_hex(self.config.base_color_hex)
        self._update_interval = 1.0 / 30.0  # 30 FPS
        self._last_update = 0.0
        self._audio_level = 0.0  # 0.0-1.0, from audio visualizer
        self._audio_level_smooth = 0.0
        self._phase = 0.0  # animation phase
        self._last_effect_time = 0.0
        self._running = False

    @property
    def state(self) -> JarvisRGBState:
        with self._state_lock:
            return self._state

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def selected_device_names(self) -> list[str]:
        return [d.name for d in self._selected_devices]

    def set_base_color(self, hex_color: str) -> None:
        """Update the base color from Jarvis core."""
        self._base_color = RGBColor.from_hex(hex_color)
        logger.debug(f"RGB base color set to {hex_color}")

    def set_state(self, state: JarvisRGBState) -> None:
        """Update the RGB state (thread-safe)."""
        with self._state_lock:
            if state == self._state:
                return
            self._state = state
            logger.debug(f"RGB state: {state.value}")

    def update_audio_level(self, level: float) -> None:
        """Update audio RMS level (0.0-1.0) for SPEAKING visualizer."""
        self._audio_level = max(0.0, min(1.0, level))

    def set_devices(self, device_names: list[str]) -> None:
        """Select devices by name fragment (case-insensitive)."""
        if not self.config.enabled:
            return
        self._selected_devices = []
        for frag in device_names:
            frag_lower = frag.lower()
            for dev in self._client.get_devices():
                if frag_lower in dev.name.lower():
                    self._selected_devices.append(dev)
                    break
        # Deduplicate by id
        seen = set()
        deduped = []
        for dev in self._selected_devices:
            if dev.id not in seen:
                seen.add(dev.id)
                deduped.append(dev)
        self._selected_devices = deduped
        logger.debug(f"RGB devices selected: {[d.name for d in self._selected_devices]}")

    def _resolve_zones(self) -> None:
        """Cache zone info for selected devices."""
        self._device_zones = {}
        for dev in self._selected_devices:
            self._device_zones[dev.id] = [
                RGBZone(name=z["name"], zone_type=z["type"], leds=z["leds"])
                for z in dev.zones
            ]

    def _apply_color_to_device(self, dev: RGBDevice, color: RGBColor,
                               brightness: int = 100) -> bool:
        """Apply a solid color to a device (or all its zones)."""
        if not self._connected:
            return False

        # Scale color by brightness
        scale = brightness / 100.0
        r = max(0, min(255, int(color.r * scale)))
        g = max(0, min(255, int(color.g * scale)))
        b = max(0, min(255, int(color.b * scale)))
        scaled = RGBColor(r, g, b)

        # Try to set all LEDs on device first
        success = self._client.set_device_color(dev, scaled)

        # If that fails, try per-zone
        if not success:
            for zone in self._device_zones.get(dev.id, []):
                zone_dict = {"name": zone.name, "type": zone.zone_type, "leds": zone.leds}
                if not self._client.set_device_color(dev, scaled, zone_dict):
                    logger.debug(f"Failed to set zone {zone.name} on {dev.name}")

        return success

    def _apply_effect_to_device(self, dev: RGBDevice, effect: RGBEffectConfig) -> bool:
        """Apply a named effect to a device."""
        if not self._connected:
            return False

        effect_dict = {
            "name": effect.name,
            "duration": effect.duration,
            "speed": effect.speed,
            "intensity": effect.intensity,
            "palette": [
                {"r": c.r, "g": c.g, "b": c.b} for c in effect.palette
            ],
        }

        # Some effects need a palette; others use current color
        if not effect.palette:
            effect_dict["palette"] = [{"r": self._base_color.r,
                                       "g": self._base_color.g,
                                       "b": self._base_color.b}]

        return self._client.apply_effect(dev, effect_dict)

    def _compute_effect(self, state: JarvisRGBState) -> tuple[Optional[RGBEffectConfig], int]:
        """Compute the effect/color to apply based on current state and audio level.

        Returns (effect_config_or_None, brightness 0-100).
        """
        now = time.monotonic()
        dt = now - self._last_update
        if dt > 0:
            self._phase += dt * self.config.animation_speed

        # Smooth audio level (exponential moving average)
        alpha = 0.3
        self._audio_level_smooth = (
            alpha * self._audio_level + (1 - alpha) * self._audio_level_smooth
        )

        if state == JarvisRGBState.ERROR:
            # Red error, highest brightness
            color = RGBColor(255, 0, 0)
            brightness = 100
            effect = None

        elif state == JarvisRGBState.SPEAKING:
            # Audio visualizer: brightness follows audio RMS
            audio = self._audio_level_smooth
            brightness = max(10, min(100, int(audio * self.config.global_brightness * 1.5)))
            # Pulse: subtle brightness variation based on audio + phase
            pulse = 0.85 + 0.15 * math.sin(self._phase * 2 * math.pi * 2)
            color = RGBColor(
                int(self._base_color.r * brightness / 100 * pulse),
                int(self._base_color.g * brightness / 100 * pulse),
                int(self._base_color.b * brightness / 100 * pulse),
            )
            effect = None  # Direct color, not effect

        elif state == JarvisRGBState.THINKING:
            # Slow wave: brightness oscillates slowly
            wave = 0.5 + 0.5 * math.sin(self._phase * 2 * math.pi * 0.5)
            brightness = max(30, int(30 + wave * 40 * self.config.animation_speed))
            color = RGBColor(
                int(self._base_color.r * brightness / 100),
                int(self._base_color.g * brightness / 100),
                int(self._base_color.b * brightness / 100),
            )
            effect = None

        elif state == JarvisRGBState.LISTENING:
            # Fast pulse: quick energy movement
            pulse = 0.6 + 0.4 * abs(math.sin(self._phase * 2 * math.pi * 4))
            brightness = max(50, int(50 + pulse * 50 * self.config.animation_speed))
            color = RGBColor(
                int(self._base_color.r * brightness / 100),
                int(self._base_color.g * brightness / 100),
                int(self._base_color.b * brightness / 100),
            )
            effect = None

        else:  # IDLE
            # Slow breathing
            breathe = 0.5 + 0.5 * math.sin(self._phase * 2 * math.pi * 0.25)
            brightness = max(20, int(20 + breathe * 30))
            color = RGBColor(
                int(self._base_color.r * brightness / 100),
                int(self._base_color.g * brightness / 100),
                int(self._base_color.b * brightness / 100),
            )
            effect = None

        self._last_update = now
        return effect, brightness

    def _apply_current_effect(self) -> None:
        """Apply the current effect to all selected devices."""
        if not self._connected or not self._selected_devices:
            return

        with self._state_lock:
            state = self._state

        effect, brightness = self._compute_effect(state)

        for dev in self._selected_devices:
            if effect is not None:
                self._apply_effect_to_device(dev, effect)
            else:
                self._apply_color_to_device(dev, self._base_color, brightness)

    def _run_loop(self) -> None:
        """Background update loop (non-blocking)."""
        self._running = True
        logger.debug("RGB state manager loop started")

        # Initial connection attempt
        if not self._connect():
            logger.warning("RGB: initial connection failed, will retry")

        last_retry = 0.0
        while not self._stop.is_set():
            now = time.monotonic()

            # Reconnect if disconnected and enough time has passed
            if not self._connected and now - last_retry > 5.0:
                last_retry = now
                self._connect()

            # Apply effect if connected and time for update
            if self._connected and now - self._last_update >= self._update_interval:
                try:
                    self._apply_current_effect()
                except Exception as exc:
                    logger.debug(f"RGB update error: {exc}")

            # Sleep in small increments to allow quick stop
            self._stop.wait(self._update_interval)

        self._running = False
        logger.debug("RGB state manager loop stopped")

    def _connect(self) -> bool:
        """Attempt to connect to OpenRGB and select devices."""
        try:
            if not self._client.connect():
                return False
            self._connected = True
            self._resolve_zones()
            self.set_devices(self.config.devices)
            logger.debug(
                f"RGB connected: {len(self._selected_devices)} devices selected"
            )
            return True
        except Exception as exc:
            self._connected = False
            self._last_error = str(exc)
            logger.warning(f"RGB connection failed: {exc}")
            return False

    def start(self) -> None:
        """Start the background update loop."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the update loop and disconnect."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._client.disconnect()
        self._connected = False
        self._selected_devices = []
        logger.debug("RGB state manager stopped")

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def get_status(self) -> dict:
        """Return status for UI/settings."""
        return {
            "enabled": self.config.enabled,
            "connected": self._connected,
            "running": self.is_running(),
            "state": self._state.value,
            "devices": [d.name for d in self._selected_devices],
            "base_color": self._base_color.to_hex(),
            "last_error": self._client.last_error,
        }

    def test_effect(self, state: Optional[JarvisRGBState] = None) -> bool:
        """Test a specific effect/color for 2 seconds (for settings UI)."""
        if not self._connected:
            return False

        test_state = state or self._state
        original_state = self._state
        try:
            with self._state_lock:
                self._state = test_state
            # Force update
            self._last_update = 0.0
            time.sleep(0.5)
            self._apply_current_effect()
            time.sleep(1.5)
            return True
        except Exception as exc:
            logger.debug(f"Test effect failed: {exc}")
            return False
        finally:
            with self._state_lock:
                self._state = original_state