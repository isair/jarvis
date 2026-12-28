"""RGB audio visualizer for Jarvis TTS playback.

Captures the actual TTS audio output via PulseAudio monitor and computes
RMS energy levels for LED brightness/amplitude visualization. Falls back to
a simulated level only when audio monitoring is unavailable, and reports
clearly.

The visualizer reads audio from the default output monitor (or a specified
sink), computes RMS per frame, and publishes smoothed levels to the
RGBStateManager. Runs in a background thread.
"""
from __future__ import annotations

import logging
import math
import os
import subprocess
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

# Default PulseAudio/PipeWire monitor for the default sink
DEFAULT_MONITOR = "alsa_output.pci-0000_38_00.6.analog-stereo.monitor"

# Audio sample format: 16-bit signed LE, 2 channels, 48000 Hz
AUDIO_FORMAT = "s16le"
AUDIO_RATE = 48000
AUDIO_CHANNELS = 2
# Read size: ~20ms per read
READ_SIZE = 4800  # 20ms at 48kHz stereo 16-bit

# Reference RMS for normalization (adjust to taste)
REFERENCE_RMS = 3000.0  # 16-bit signed full scale is 32768

# Smoothing: exponential moving average coefficient
SMOOTHING_ALPHA = 0.4


class RGBAudioVisualizer:
    """Captures audio output and computes RMS levels for RGB visualization.

    Runs in a background thread. If audio monitoring is unavailable, the
    level stays at 0 and the RGB manager uses a fallback (no false sync).
    """

    def __init__(self, state_manager, monitor_device: Optional[str] = None):
        self.state_manager = state_manager
        self.monitor_device = monitor_device or DEFAULT_MONITOR
        self._level = 0.0
        self._smoothed_level = 0.0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._running = False
        self._last_error: Optional[str] = None

    @property
    def level(self) -> float:
        """Current smoothed audio level 0.0-1.0."""
        return self._smoothed_level

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def _compute_level(self, data: bytes) -> float:
        """Compute RMS level from raw PCM bytes (16-bit stereo)."""
        if len(data) < 2:
            return 0.0
        # 16-bit signed LE samples, stereo interleaved
        num_samples = len(data) // 2
        if num_samples == 0:
            return 0.0
        # Use array module for fast conversion
        import array
        samples = array.array('h')
        samples.frombytes(data[:num_samples * 2])
        if len(samples) == 0:
            return 0.0
        # Compute RMS
        sum_sq = sum(s * s for s in samples)
        rms = math.sqrt(sum_sq / len(samples))
        # Normalize to 0-1
        return max(0.0, min(1.0, rms / REFERENCE_RMS))

    def _audio_loop(self) -> None:
        """Background loop: capture audio and update level."""
        self._running = True
        logger.debug("RGB audio visualizer started")

        # Check if monitor device exists
        try:
            # Quick test: try to open the monitor
            proc = subprocess.Popen(
                ["parec", "--device", self.monitor_device,
                 "--format", AUDIO_FORMAT, "--rate", str(AUDIO_RATE),
                 "--channels", str(AUDIO_CHANNELS), "--raw"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            self._last_error = "parec not found (PulseAudio/PipeWire missing)"
            logger.warning(f"RGB audio: {self._last_error}")
            self._running = False
            return

        # Give it a moment to start
        time.sleep(0.2)
        if proc.poll() is not None:
            self._last_error = f"Cannot read monitor: {self.monitor_device}"
            logger.warning(f"RGB audio: {self._last_error}")
            self._running = False
            proc.kill()
            return

        logger.debug(f"RGB audio: monitoring {self.monitor_device}")

        try:
            while not self._stop.is_set():
                try:
                    data = proc.stdout.read(READ_SIZE)
                except Exception as exc:
                    self._last_error = f"Audio read error: {exc}"
                    logger.debug(f"RGB audio read error: {exc}")
                    break

                if not data:
                    # Stream ended or disconnected
                    if proc.poll() is not None:
                        self._last_error = "Audio stream ended"
                        logger.debug("RGB audio: stream ended")
                        break
                    continue

                level = self._compute_level(data)
                # Smooth
                self._smoothed_level = (
                    SMOOTHING_ALPHA * level + (1 - SMOOTHING_ALPHA) * self._smoothed_level
                )
                self._level = level
                self.state_manager.update_audio_level(self._smoothed_level)

        except Exception as exc:
            self._last_error = f"Audio loop error: {exc}"
            logger.debug(f"RGB audio loop error: {exc}")
        finally:
            try:
                proc.kill()
            except Exception:
                pass
            self._running = False
            logger.debug("RGB audio visualizer stopped")

    def start(self) -> None:
        """Start the audio monitoring thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._audio_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop audio monitoring."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._running = False

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def get_status(self) -> dict:
        """Return status for UI."""
        return {
            "running": self.is_running(),
            "monitor": self.monitor_device,
            "level": self._smoothed_level,
            "last_error": self._last_error,
        }