"""TTS audio visualizer for Jarvis RGB lighting.

The visualizer polls a provider that returns the RMS level of the audio
the Jarvis TTS engine is actually playing. It deliberately does not open
a desktop/PulseAudio monitor: that would include music and other apps and
would not prove the LEDs follow Jarvis TTS.

If no provider is configured, the visualizer reports that audio sync is
disabled and keeps the level at 0. It never fabricates an audio level.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)

UPDATE_INTERVAL = 1.0 / 30.0
SMOOTHING_ALPHA = 0.4


class RGBAudioVisualizer:
    """Poll a TTS audio provider and publish smoothed levels to the manager.

    ``audio_provider`` must return a 0.0-1.0 RMS level for the current TTS
    audio, or None/0 when there is no audio. A missing provider is an
    explicit error, not a silent fallback to system audio.
    """

    def __init__(self, state_manager,
                 audio_provider: Optional[Callable[[], float]] = None):
        self.state_manager = state_manager
        self._audio_provider = audio_provider
        self._level = 0.0
        self._smoothed_level = 0.0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._running = False
        self._last_error: Optional[str] = None
        self._last_audio_log = 0.0

    @property
    def level(self) -> float:
        return self._smoothed_level

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def _audio_loop(self) -> None:
        self._running = True
        logger.debug("RGB TTS audio visualizer started")
        try:
            while not self._stop.is_set():
                if self._audio_provider is None:
                    self._last_error = (
                        "No TTS audio provider configured; audio sync disabled"
                    )
                else:
                    try:
                        level = float(self._audio_provider() or 0.0)
                    except Exception as exc:
                        self._last_error = f"TTS audio provider error: {exc}"
                        level = 0.0
                    else:
                        self._last_error = None
                        level = max(0.0, min(1.0, level))
                        self._level = level
                        self._smoothed_level = (
                            SMOOTHING_ALPHA * level
                            + (1 - SMOOTHING_ALPHA) * self._smoothed_level
                        )
                        self.state_manager.update_audio_level(self._smoothed_level)
                        now_log = time.monotonic()
                        if (self._smoothed_level > 0.005
                                and now_log - self._last_audio_log >= 0.25):
                            self._last_audio_log = now_log
                            brightness = max(8, min(100, int(self._smoothed_level * 100 * 1.6)))
                            print(f"[RGB-AUDIO] rms={self._smoothed_level:.2f} brightness={brightness} source=HomeAssistantTTS", flush=True)
                self._stop.wait(UPDATE_INTERVAL)
        finally:
            self._running = False
            logger.debug("RGB TTS audio visualizer stopped")

    def start(self) -> None:
        """Start the polling thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._audio_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the polling thread."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._running = False

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def get_status(self) -> dict:
        """Return status for logs/UI."""
        return {
            "running": self.is_running(),
            "provider_configured": self._audio_provider is not None,
            "level": self._smoothed_level,
            "last_error": self._last_error,
        }