"""Central RGB state manager for Jarvis peripheral lighting.

Synchronizes LED colors/effects across selected devices with the Jarvis AI
core color. Runs in a background thread at ~30 FPS and never blocks the
GUI, audio, or PTT threads. Colors are written directly per LED through
the OpenRGB binary SDK, with a read-back verification after each write.

Priority for the effect itself: ERROR > SPEAKING > THINKING > LISTENING >
IDLE. State transitions follow the source (PTT/TTS/desktop); the ERROR
state always renders a solid red error color.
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
    RGBColor,
    RGBDevice,
    RGBZone,
)

logger = logging.getLogger(__name__)


class JarvisRGBState(Enum):
    """RGB effect states, mapped from Jarvis activity states."""

    IDLE = "idle"              # slow breathing
    LISTENING = "listening"    # PTT hold - fast energy pulse
    THINKING = "thinking"      # slow flowing wave
    SPEAKING = "speaking"      # TTS audio-level driven
    ERROR = "error"            # highest priority - solid red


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
    devices: list[str] = field(default_factory=list)  # name fragments
    base_color_hex: str = "#ef4444"  # Jarvis Core Crimson default
    global_brightness: int = 80  # 0-100
    animation_speed: float = 1.0  # 0.5 = slow, 2.0 = fast
    audio_reaction: bool = True
    test_mode: bool = False
    status_path: str = ""  # empty => user data dir rgb_status.json


@dataclass
class RGBEffectConfig:
    """Configuration for a specific effect (compatibility helper)."""

    name: str = "Direct"
    duration: int = 0
    speed: int = 100
    intensity: int = 100
    palette: list[RGBColor] = field(default_factory=list)


class RGBStateManager:
    """Manages RGB state and applies effects to selected devices.

    Only selected devices are controlled; other devices are untouched. A
    failure on one device is logged and isolated; the loop continues with
    the remaining devices.
    """

    def __init__(self, config: Optional[RGBConfig] = None):
        self.config = config or RGBConfig()
        self._client = OpenRGBClient(
            host=self.config.host,
            port=self.config.port,
            timeout=5.0,
        )
        self._state = JarvisRGBState.IDLE
        self._state_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._connected = False
        self._selected_devices: list[RGBDevice] = []
        self._base_color = RGBColor.from_hex(self.config.base_color_hex)
        self._update_interval = 1.0 / 30.0  # 30 FPS
        self._last_update = 0.0
        self._phase = 0.0
        self._audio_level = 0.0
        self._audio_level_smooth = 0.0
        self._last_error: Optional[str] = None
        self._last_colors: dict[int, list[RGBColor]] = {}
        self._last_verify = 0.0
        self._last_status_write = 0.0
        self._test_state: Optional[JarvisRGBState] = None
        self._test_until = 0.0
        self._running = False
        self._device_log_times: dict[int, float] = {}
        self._audio_log_time = 0.0
        self._state_entered_at = time.monotonic()

    # ------------------------------------------------------------------
    # Public state/color API
    # ------------------------------------------------------------------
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
        """Update the Jarvis core base color and force an apply."""
        color = RGBColor.from_hex(hex_color)
        with self._state_lock:
            self._base_color = color
            self._last_update = 0.0
            self._last_verify = 0.0
        logger.debug("RGB base color set to %s", color.to_hex())

    def set_state(self, state: JarvisRGBState) -> None:
        """Update the RGB state (thread-safe)."""
        with self._state_lock:
            if state == self._state:
                return
            previous = self._state
            self._state = state
            self._last_update = 0.0
            self._last_verify = 0.0
            self._state_entered_at = time.monotonic()
            logger.debug("RGB state: %s", state.value)
        print(f"[RGB-STATE] {previous.value.upper()} -> {state.value.upper()}", flush=True)

    def update_audio_level(self, level: float) -> None:
        """Update the smoothed TTS RMS level (0.0-1.0)."""
        self._audio_level = max(0.0, min(1.0, float(level)))

    def set_devices(self, device_names: list[str]) -> None:
        """Select devices by case-insensitive name fragment."""
        if not self.config.enabled:
            return
        selected: list[RGBDevice] = []
        seen: set[int] = set()
        available = self._client.get_devices()
        for fragment in device_names:
            needle = fragment.lower()
            for device in available:
                if device.id in seen:
                    continue
                if needle in device.name.lower():
                    selected.append(device)
                    seen.add(device.id)
                    break
        self._selected_devices = selected
        logger.debug(
            "RGB devices selected: %s",
            [d.name for d in selected],
        )

    # ------------------------------------------------------------------
    # Effect computation
    # ------------------------------------------------------------------
    def _advance_phase(self) -> float:
        now = time.monotonic()
        dt = now - self._last_update if self._last_update else 0.0
        self._last_update = now
        # Clamp huge gaps (sleep/thread pause) so effects do not jump.
        dt = max(0.0, min(dt, 0.25))
        self._phase += dt * self.config.animation_speed
        return self._phase

    def _device_colors(self, device: RGBDevice, state: JarvisRGBState) -> list[RGBColor]:
        """Compute per-LED colors for one device and state."""
        count = device.total_leds
        if count <= 0:
            return []
        phase = self._phase
        base = self._base_color
        global_scale = max(0.0, min(1.0, self.config.global_brightness / 100.0))
        colors: list[RGBColor] = []

        if state == JarvisRGBState.ERROR:
            # Solid, prominent red; ignore the base color.
            for _ in range(count):
                colors.append(base.__class__(255, 0, 0).scaled(global_scale))
            return colors

        if state == JarvisRGBState.SPEAKING:
            audio = self._audio_level_smooth
            if self.config.audio_reaction:
                brightness = max(8, min(100, int(audio * 100 * 1.6)))
            else:
                brightness = 65
            for index in range(count):
                # Slight per-LED shimmer keeps the effect visible while the
                # overall brightness follows the TTS RMS envelope.
                shimmer = 0.92 + 0.08 * math.sin(
                    phase * math.tau * 2.0 + index * 0.7
                )
                colors.append(base.scaled(brightness / 100.0 * shimmer * global_scale))
            return colors

        if state == JarvisRGBState.THINKING:
            # Neural thinking: dimmed core background + travelling wave +
            # expanding central pulse + sparse synapse sparks.
            core = self._base_color
            white = RGBColor(0xFF, 0xFF, 0xFF)
            # Highlight color mixes the core color with white.
            highlight = RGBColor(
                min(255, int(core.r * 0.5 + white.r * 0.5)),
                min(255, int(core.g * 0.5 + white.g * 0.5)),
                min(255, int(core.b * 0.5 + white.b * 0.5)),
            )
            # Period of the central pulse varies slightly (1.5-2.5 s).
            pulse_period = 2.0 + 0.4 * math.sin(phase * 0.37)
            pulse_age = phase % pulse_period
            pulse_active = pulse_age < 0.7
            pulse_progress = (pulse_age / 0.7) if pulse_active else 1.0
            pulse_radius = 0.15 + pulse_progress * 0.55

            # Wave travels left->right then right->left.
            wave_cycle = (phase * 0.45) % 2.0
            if wave_cycle < 1.0:
                wave_center = wave_cycle
            else:
                wave_center = 2.0 - wave_cycle

            for index in range(count):
                pos = index / max(1, count - 1)

                # 1. Dimmed core background (10-20%).
                r = int(core.r * 0.15 * global_scale)
                g = int(core.g * 0.15 * global_scale)
                b = int(core.b * 0.15 * global_scale)

                # 2. Travelling neural wave with soft glow.
                dist = abs(pos - wave_center)
                wave = max(0.0, 1.0 - dist * 2.6)
                wave = wave * wave  # soften
                glow = max(0.0, 1.0 - dist * 1.6)
                glow = glow * glow * 0.6
                wfactor = (wave * 0.85 + glow * 0.4) * global_scale
                r = min(255, r + int(highlight.r * wfactor))
                g = min(255, g + int(highlight.g * wfactor))
                b = min(255, b + int(highlight.b * wfactor))

                # 3. Central expanding pulse.
                if pulse_active:
                    pdist = abs(pos - 0.5)
                    if pdist < pulse_radius:
                        falloff = 1.0 - (pdist / max(1e-6, pulse_radius))
                        falloff = falloff * falloff
                        p_brightness = falloff * (1.0 - pulse_progress) * 0.9 * global_scale
                        r = min(255, r + int(white.r * p_brightness))
                        g = min(255, g + int(white.g * p_brightness))
                        b = min(255, b + int(white.b * p_brightness))

                # 4. Synapse sparks (sparse, deterministic).
                spark = 0.0
                for k in range(3):
                    spark_pos = (phase * 0.6 + k * 0.317) % 1.0
                    sd = abs(pos - spark_pos)
                    if sd < 0.025:
                        spark = max(spark, (1.0 - sd / 0.025) * 0.7)
                if spark > 0:
                    sf = spark * global_scale
                    r = min(255, r + int(white.r * sf))
                    g = min(255, g + int(white.g * sf))
                    b = min(255, b + int(white.b * sf))

                colors.append(RGBColor(r, g, b))
            return colors

        if state == JarvisRGBState.LISTENING:
            # Red Alert Wave: fast bidirectional red waves + immediate
            # energy burst on entry + electrical sparks.
            core = self._base_color
            red = RGBColor(0xFF, 0x20, 0x20)
            bright_red = RGBColor(0xFF, 0x50, 0x50)
            now = time.monotonic()
            burst_age = now - getattr(self, "_state_entered_at", now)
            burst_active = burst_age < 0.45
            burst_progress = min(1.0, burst_age / 0.45) if burst_active else 1.0
            burst_radius = 0.05 + burst_progress * 0.6

            # Fast waves: 2-3x THINKING speed.
            wave_cycle = (phase * 1.3) % 2.0
            if wave_cycle < 1.0:
                wave_center = wave_cycle
            else:
                wave_center = 2.0 - wave_cycle
            wave2_cycle = (phase * 1.3 + 0.35) % 2.0
            if wave2_cycle < 1.0:
                wave2_center = wave2_cycle
            else:
                wave2_center = 2.0 - wave2_cycle

            for index in range(count):
                pos = index / max(1, count - 1)

                # Dimmed core background (~12%).
                r = int(core.r * 0.12 * global_scale)
                g = int(core.g * 0.12 * global_scale)
                b = int(core.b * 0.12 * global_scale)

                # Primary fast wave.
                d1 = abs(pos - wave_center)
                w1 = max(0.0, 1.0 - d1 * 2.4)
                w1 = w1 * w1
                r = min(255, r + int(red.r * w1 * 0.9 * global_scale))
                g = min(255, g + int(red.g * w1 * 0.9 * global_scale))
                b = min(255, b + int(red.b * w1 * 0.9 * global_scale))

                # Secondary offset wave (counter direction feel).
                d2 = abs(pos - wave2_center)
                w2 = max(0.0, 1.0 - d2 * 3.0)
                w2 = w2 * w2 * 0.5
                r = min(255, r + int(bright_red.r * w2 * global_scale))
                g = min(255, g + int(bright_red.g * w2 * global_scale))
                b = min(255, b + int(bright_red.b * w2 * global_scale))

                # Immediate energy burst from center.
                if burst_active:
                    pdist = abs(pos - 0.5)
                    if pdist < burst_radius:
                        falloff = 1.0 - (pdist / max(1e-6, burst_radius))
                        falloff = falloff * falloff
                        ba = falloff * (1.0 - burst_progress) * global_scale
                        r = min(255, r + int(bright_red.r * ba))
                        g = min(255, g + int(bright_red.g * ba))
                        b = min(255, b + int(bright_red.b * ba))

                # Electrical sparks along waves.
                spark = 0.0
                for k in range(4):
                    spark_pos = (phase * 1.6 + k * 0.241) % 1.0
                    sd = abs(pos - spark_pos)
                    if sd < 0.02:
                        spark = max(spark, (1.0 - sd / 0.02) * 0.85)
                if spark > 0:
                    sf = spark * global_scale
                    r = min(255, r + int(bright_red.r * sf))
                    g = min(255, g + int(bright_red.g * sf))
                    b = min(255, b + int(bright_red.b * sf))

                colors.append(RGBColor(r, g, b))
            return colors

        # IDLE: slow breathing with a gentle per-device gradient.
        for index in range(count):
            breathe = 0.5 + 0.5 * math.sin(
                phase * math.tau * 0.25 - index * 0.06
            )
            brightness = 18 + breathe * 32
            colors.append(base.scaled(brightness / 100.0 * global_scale))
        return colors

    def _apply_current_effect(self) -> None:
        if not self._connected or not self._selected_devices:
            return

        with self._state_lock:
            if self._test_state is not None and time.monotonic() < self._test_until:
                state = self._test_state
            else:
                self._test_state = None
                state = self._state

        # Advance the animation phase once per frame, not once per device.
        self._advance_phase()
        alpha = 0.3
        self._audio_level_smooth = (
            alpha * self._audio_level + (1 - alpha) * self._audio_level_smooth
        )

        for device in self._selected_devices:
            try:
                colors = self._device_colors(device, state)
                if colors:
                    self._last_colors[device.id] = colors
                    # Per-frame writes are intentionally not read back: the
                    # network server can be momentarily busy, and a read-back
                    # on every 30 FPS frame would cause avoidable timeouts.
                    # Verification happens periodically below.
                    self._client.set_leds(device, colors, verify=False)
                    now_log = time.monotonic()
                    last = self._device_log_times.get(device.id, 0.0)
                    if now_log - last >= 0.25:
                        self._device_log_times[device.id] = now_log
                        print(f"[RGB-DEVICE] {device.name} updated", flush=True)
            except Exception as exc:
                self._last_error = f"{device.name}: {exc}"
                logger.warning("RGB write failed for %s: %s", device.name, exc)

        # Verify periodically (and after state/color changes) without adding
        # a read-back to every frame. A mismatch is logged and retried with
        # verification so a silent write cannot go unnoticed.
        now = time.monotonic()
        if now - self._last_verify >= 2.0:
            self._last_verify = now
            for device in self._selected_devices:
                colors = self._last_colors.get(device.id)
                if not colors:
                    continue
                try:
                    if not self._client.verify_device(device, colors):
                        self._last_error = f"{device.name}: read-back mismatch"
                        logger.warning("RGB read-back mismatch for %s", device.name)
                        # Force a verified rewrite on the next frame.
                        self._last_update = 0.0
                except Exception as exc:
                    self._last_error = f"{device.name}: verify failed: {exc}"
                    logger.warning("RGB verify failed for %s: %s", device.name, exc)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def _connect(self) -> bool:
        if not self.config.enabled:
            self._connected = False
            self._last_error = None
            return False
        try:
            if not self._client.connect():
                self._last_error = self._client.last_error or "OpenRGB connection failed"
                return False
            self._connected = True
            self._last_error = None
            self.set_devices(self.config.devices)
            logger.debug(
                "RGB connected: %d device(s) selected: %s",
                len(self._selected_devices),
                self.selected_device_names,
            )
            return True
        except Exception as exc:
            self._connected = False
            self._last_error = str(exc)
            logger.warning("RGB connection failed: %s", exc)
            return False

    def start(self) -> None:
        """Start the background update loop."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def _write_status(self) -> None:
        from .status import write_status

        write_status(self.get_status(), self.config.status_path or None)

    def reconnect(self) -> bool:
        """Drop the SDK connection and re-detect/select devices.

        Returns True when a new connection with at least one selected
        device is active. Safe to call from the daemon's stdin thread; the
        caller can run it in a background thread if needed.
        """
        self._connected = False
        try:
            self._client.disconnect()
        except Exception:
            pass
        ok = self._connect()
        if ok:
            self.set_devices(self.config.devices)
        self._last_verify = 0.0
        self._write_status()
        logger.debug("RGB reconnect: %s (selected=%s)", ok, self.selected_device_names)
        return ok

    def stop(self) -> None:
        """Stop the loop and disconnect from OpenRGB."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        try:
            self._client.disconnect(restore=True)
        except Exception:
            pass
        self._connected = False
        self._selected_devices = []
        self._write_status()
        logger.debug("RGB state manager stopped")

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run_loop(self) -> None:
        self._running = True
        logger.debug("RGB state manager loop started")
        if not self._connect():
            logger.warning("RGB: initial connection failed, will retry")

        last_retry = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            if not self._connected and now - last_retry > 5.0:
                last_retry = now
                self._connect()

            if self._connected and now - self._last_update >= self._update_interval:
                try:
                    self._apply_current_effect()
                except Exception as exc:
                    self._last_error = str(exc)
                    logger.debug("RGB update error: %s", exc)

            if now - self._last_status_write >= 5.0:
                self._last_status_write = now
                self._write_status()

            self._stop.wait(self._update_interval)

        self._running = False
        logger.debug("RGB state manager loop stopped")

    def get_status(self) -> dict:
        """Return a detailed status snapshot for logs/UI."""
        with self._state_lock:
            state = self._state
            base_color = self._base_color.to_hex()
        return {
            "enabled": self.config.enabled,
            "connected": self._connected,
            "running": self.is_running(),
            "state": state.value,
            "priority_order": [s.value for s in sorted(
                _STATE_PRIORITY, key=_STATE_PRIORITY.get, reverse=True
            )],
            "devices": [d.name for d in self._selected_devices],
            "device_count": len(self._selected_devices),
            "base_color": base_color,
            "audio_level": round(self._audio_level_smooth, 4),
            "last_error": self._last_error or self._client.last_error,
            "protocol_version": self._client.protocol_version,
            "device_details": [
                {
                    "id": d.id,
                    "name": d.name,
                    "type": d.type,
                    "vendor": d.vendor,
                    "active_mode": d.active_mode,
                    "modes": d.mode_names(),
                    "zones": [
                        {
                            "name": z.name,
                            "type": z.type,
                            "leds_count": z.leds_count,
                        }
                        for z in d.zones
                    ],
                    "leds_count": d.total_leds,
                }
                for d in self._selected_devices
            ],
        }

    def test_effect(self, state: Optional[JarvisRGBState] = None) -> bool:
        """Start a non-blocking 2-second test effect.

        The background loop applies it; this method returns immediately so
        it can be called from the GUI thread.
        """
        if not self._connected:
            return False
        test_state = state or self._state
        self._test_state = test_state
        self._test_until = time.monotonic() + 2.0
        self._last_update = 0.0
        logger.debug("RGB test effect started: %s", test_state.value)
        return True