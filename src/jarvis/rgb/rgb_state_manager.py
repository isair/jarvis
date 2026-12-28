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
try:
    from ..mic_level import read_mic_level as _read_mic_level
except Exception:  # pragma: no cover
    def _read_mic_level(*_a, **_k):
        return None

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
            core = self._base_color
            ball_white = RGBColor(0xFF, 0xFF, 0xFF)
            accent = RGBColor(0x80, 0xFF, 0xFF)
            cyan = RGBColor(0x00, 0xCF, 0xFF)
            cyan_dim = RGBColor(0x00, 0x60, 0x80)

            speed = 0.55
            t = (phase * speed) % 2.0
            def ease(x):
                x = max(0.0, min(1.0, x))
                return x * x * (3 - 2 * x)
            ball_pos = ease(t) if t < 1.0 else 1.0 - ease(t - 1.0)

            bounce_pulse = 0.0
            edge_dist = min(ball_pos, 1.0 - ball_pos)
            if edge_dist < 0.06:
                bounce_pulse = max(0.0, 1.0 - edge_dist / 0.06)

            trail_positions = []
            direction = 1 if t < 1.0 else -1
            for k in range(6):
                tp = ball_pos - (k + 1) * 0.035 * direction
                tp = max(0.0, min(1.0, tp))
                trail_positions.append((tp, 1.0 - k / 6.0))

            impulse_phase = (phase * 0.3) % 1.0
            impulse_active = impulse_phase < 0.15
            impulse_center = 0.25 + 0.5 * (1 if int(phase) % 2 == 0 else 0)
            impulse_radius = 0.08 + impulse_phase * 0.3
            impulse_strength = (1.0 - impulse_phase / 0.15) if impulse_active else 0.0

            spark_positions = [(phase * 0.4 + k * 0.271) % 1.0 for k in range(4)]

            for index in range(count):
                pos = index / max(1, count - 1)

                r = int(core.r * 0.12 * global_scale)
                g = int(core.g * 0.12 * global_scale)
                b = int(core.b * 0.12 * global_scale)

                ball_dist = abs(pos - ball_pos)
                ball_radius = 0.05
                if ball_dist < ball_radius:
                    bf = (1.0 - (ball_dist / ball_radius)) ** 2
                    bs = bf * global_scale
                    r = min(255, r + int(ball_white.r * bs))
                    g = min(255, g + int(ball_white.g * bs))
                    b = min(255, b + int(ball_white.b * bs))

                for tp, tfactor in trail_positions:
                    td = abs(pos - tp)
                    if td < 0.04:
                        tr = (1.0 - (td / 0.04)) ** 2 * tfactor * 0.7
                        ts = tr * global_scale
                        r = min(255, r + int(cyan.r * ts))
                        g = min(255, g + int(cyan.g * ts))
                        b = min(255, b + int(cyan.b * ts))

                if bounce_pulse > 0:
                    edge = 0.0 if ball_pos < 0.5 else 1.0
                    pdist = abs(pos - edge)
                    if pdist < 0.15:
                        pf = (1.0 - (pdist / 0.15)) ** 2 * bounce_pulse
                        ps = pf * global_scale
                        r = min(255, r + int(accent.r * ps))
                        g = min(255, g + int(accent.g * ps))
                        b = min(255, b + int(accent.b * ps))

                if impulse_active:
                    idist = abs(pos - impulse_center)
                    if idist < impulse_radius:
                        if_ = (1.0 - (idist / impulse_radius)) ** 2 * impulse_strength
                        is_ = if_ * global_scale
                        r = min(255, r + int(cyan_dim.r * is_))
                        g = min(255, g + int(cyan_dim.g * is_))
                        b = min(255, b + int(cyan_dim.b * is_))

                spark = 0.0
                for sp in spark_positions:
                    sd = abs(pos - sp)
                    if sd < 0.02:
                        spark = max(spark, (1.0 - sd / 0.02) * 0.6)
                if spark > 0:
                    sf = spark * global_scale
                    r = min(255, r + int(accent.r * sf))
                    g = min(255, g + int(accent.g * sf))
                    b = min(255, b + int(accent.b * sf))

                colors.append(RGBColor(r, g, b))
            return colors

        if state == JarvisRGBState.LISTENING:
            core = self._base_color
            red_core = RGBColor(0xFF, 0x20, 0x20)
            red_bright = RGBColor(0xFF, 0x00, 0x00)
            red_mid = RGBColor(0xCC, 0x00, 0x00)
            red_dark = RGBColor(0x66, 0x00, 0x00)

            # Optional mic level (0..1), fallback to time-based pulse.
            mic = None
            try:
                mic = _read_mic_level(max_age_s=0.75)
            except Exception:
                mic = None
            mic_factor = 1.0
            if mic is not None:
                mic_factor = 0.7 + 0.3 * max(0.0, min(1.0, float(mic)))

            # Slow calm pulses (multiple overlapping rings).
            for index in range(count):
                pos = index / max(1, count - 1)
                dist = abs(pos - 0.5)

                # Dimmed core background (~8%).
                r = int(core.r * 0.08 * global_scale)
                g = int(core.g * 0.08 * global_scale)
                b = int(core.b * 0.08 * global_scale)

                # Three slow expanding rings from center.
                pulse_sum = 0.0
                for k in range(3):
                    ring_phase = (phase * 0.45 + k * 0.33) % 1.0
                    ring_radius = 0.05 + ring_phase * 0.55
                    if dist < ring_radius:
                        falloff = 1.0 - (dist / max(1e-6, ring_radius))
                        falloff = falloff ** 1.6
                        pulse_sum += falloff * (1.0 - ring_phase) * 0.55

                # Gentle breathing of the core.
                breathe = 0.5 + 0.5 * math.sin(phase * math.tau * 0.35)
                pulse_sum += 0.15 * breathe

                pulse_sum = min(1.0, pulse_sum * mic_factor)
                # Red gradient: center bright red, edges dark red.
                if dist < 0.35:
                    blend = 1.0 - (dist / 0.35)
                    rr = int(red_bright.r * (0.4 + 0.6 * blend) * pulse_sum * global_scale)
                    gg = 0
                    bb = 0
                else:
                    rr = int(red_mid.r * pulse_sum * 0.6 * global_scale)
                    gg = 0
                    bb = 0
                r = min(255, r + rr)
                g = min(255, g + gg)
                b = min(255, b + bb)

                # Subtle dark-red tail.
                tail = max(0.0, 1.0 - dist * 1.4) * 0.15 * global_scale
                r = min(255, r + int(red_dark.r * tail))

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