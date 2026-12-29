"""State controller connecting push-to-talk events to the voice HUD.

The controller owns one overlay and a small state machine. It never starts
audio and never runs a second STT/TTS pipeline: it observes the existing
``PushToTalkController`` / PTT engine states and translates them into
LISTENING, PROCESSING and SPEAKING.

A PTT release produces a transient local IDLE acknowledgement before the
daemon reports DEACTIVATION_SOUND/TRANSCRIBING. The controller therefore
waits for engine progress (or a short watchdog) instead of hiding the overlay
on that intermediate IDLE. The overlay is hidden by the real terminal state:
IDLE after speech/processing, or ERROR.
"""

from __future__ import annotations
from typing import Optional

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from desktop_app.push_to_talk import PTTState


class VoiceHUDController(QObject):
    """Owns one HUD and translates PTT states into HUD states."""

    state_changed = pyqtSignal(str)

    def __init__(
        self,
        overlay=None,
        hud=None,
        parent=None,
        enabled: bool = True,
        watchdog_ms: int = 6000,
        display_mode: str = "always_large",
        small_position: str = "bottom_right",
    ):
        super().__init__(parent)
        self._hud = hud
        if overlay is None:
            if hud is None:
                from desktop_app.voice_hud_widget import VoiceHUD

                hud = VoiceHUD()
            from desktop_app.voice_hud_ipc import InProcessOverlay

            overlay = InProcessOverlay(hud)
        self._overlay = overlay
        self._screen = None
        self._output_metadata = None
        self._theme = None
        self._size_percent = 65
        self._enabled = bool(enabled)
        self._state = "HIDDEN"
        self._interaction = False
        self._awaiting_engine = False
        self._seen_speech = False
        self._engine_progress = False
        self._watchdog = QTimer(self)
        self._watchdog.setSingleShot(True)
        self._watchdog.setInterval(max(100, int(watchdog_ms)))
        self._watchdog.timeout.connect(self._on_watchdog)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(1000)
        self._preview_timer.timeout.connect(self._finish_preview)
        self._preview_active = False
        self._preview_token = 0
        self._preview_core = None
        self._display_mode = str(display_mode or "always_large")
        self._small_position = str(small_position or "bottom_right")
        self._shutdown = False

    # -- public API ---------------------------------------------------------

    @property
    def hud(self):
        return self._hud

    @property
    def state(self) -> str:
        return self._state

    def configure(self, screen=None, theme=None, size_percent=None,
                  output_metadata=None, display_mode=None, small_position=None,
                  small_size_percent=None) -> bool:
        if screen is not None:
            self._screen = screen
        if output_metadata is not None:
            self._output_metadata = output_metadata
            self._screen = getattr(output_metadata, "name", self._screen)
        if theme is not None:
            self._theme = theme
        if size_percent is not None:
            self._size_percent = max(1, min(100, int(size_percent)))
        if display_mode is not None:
            self._display_mode = str(display_mode)
        if small_position is not None:
            self._small_position = str(small_position)
        kwargs = {
            "screen": self._screen,
            "theme": self._theme,
            "size_percent": self._size_percent,
            "display_mode": self._display_mode,
            "small_position": self._small_position,
        }
        if getattr(self, "_output_metadata", None) is not None:
            kwargs["output_metadata"] = self._output_metadata
        try:
            return self._overlay.configure(**kwargs)
        except TypeError:
            fallback = {
                "screen": self._screen,
                "theme": self._theme,
                "size_percent": self._size_percent,
            }
            if getattr(self, "_output_metadata", None) is not None:
                fallback["output_metadata"] = self._output_metadata
            try:
                return self._overlay.configure(**fallback)
            except TypeError:
                return self._overlay.configure(self._screen, self._theme, self._size_percent)

    def _ensure_configured(self) -> None:
        if self._screen is not None or self._theme is not None:
            self.configure(self._screen, self._theme, self._size_percent)

    def set_enabled(self, enabled: bool) -> None:
        if self._shutdown:
            return
        enabled = bool(enabled)
        if enabled == self._enabled:
            return
        self._enabled = enabled
        if not enabled:
            self._reset()
            self._state = "HIDDEN"
            self._overlay.set_state("HIDDEN")
            self.state_changed.emit("HIDDEN")

    def handle_ptt_state(self, state: str) -> None:
        # F9/voice activity always wins over a transient core preview.
        self._cancel_preview()
        if not self._enabled:
            return
        try:
            value = PTTState(state)
        except ValueError:
            return

        if value == PTTState.ERROR:
            self._handle_error("PTT error")
            return
        if value == PTTState.IDLE:
            self._handle_idle()
            return
        if value == PTTState.RECORDING:
            self._interaction = True
            self._seen_speech = False
            self._engine_progress = False
            self._awaiting_engine = False
            self._watchdog.stop()
            self._set_state("LISTENING")
            return
        if value in (PTTState.KEY_HOLD_PENDING, PTTState.ACTIVATION_SOUND):
            # A new press starts a fresh turn; reset any stale turn state and
            # make sure the overlay process has the current screen/theme.
            self._ensure_configured()
            self._interaction = True
            self._seen_speech = False
            self._engine_progress = False
            self._awaiting_engine = False
            self._watchdog.stop()
            self._set_state("LISTENING")
            return
        if value in (
            PTTState.DEACTIVATION_SOUND,
            PTTState.TRANSCRIBING,
            PTTState.PROCESSING,
        ):
            self._interaction = True
            self._seen_speech = False
            self._engine_progress = True
            self._awaiting_engine = False
            self._watchdog.stop()
            self._set_state("PROCESSING")
            return
        if value == PTTState.SPEAKING:
            self._interaction = True
            self._seen_speech = True
            self._engine_progress = True
            self._awaiting_engine = False
            self._watchdog.stop()
            self._set_state("SPEAKING")
            return

    def handle_key_released(self) -> None:
        self._cancel_preview()
        if not self._enabled:
            return
        self._interaction = True
        self._seen_speech = False
        self._engine_progress = False
        self._awaiting_engine = True
        self._watchdog.start()
        self._set_state("PROCESSING")

    def handle_error(self, message: str = "") -> None:
        self._handle_error(message or "PTT error")

    def _set_state(self, state: str) -> None:
        if self._state == state:
            return
        self._state = state
        ok = self._overlay.set_state(state)
        if not ok and state != "HIDDEN":
            from jarvis.debug import debug_log

            detail = getattr(self._overlay, "last_error", "") or "unknown error"
            debug_log(f"voice HUD rejected state {state}: {detail}", "voice_hud")
        self.state_changed.emit(state)

    # -- core preview -----------------------------------------------------

    def preview_core(self, core_theme=None, duration_ms: int = 1000, **kwargs) -> bool:
        """Show one energy core on the desktop for exactly ``duration_ms``.

        This reuses the existing voice HUD overlay; it does not start audio,
        STT, TTS or any second overlay process. The saved core selection is
        not changed.
        """
        if core_theme is None:
            core_theme = kwargs.get("core") or kwargs.get("theme") or kwargs.get("core_theme")
        if core_theme is None:
            return False
        try:
            from jarvis.core_themes import resolve_core_theme

            core_theme = resolve_core_theme(str(core_theme))
        except Exception:
            core_theme = str(core_theme)
        if getattr(self, "_shutdown", False):
            return False
        # Cancel any running preview so a new selection restarts the timer.
        self._cancel_preview(keep_state=False)
        self._preview_core = core_theme
        self._preview_token += 1
        token = self._preview_token
        self._preview_active = True

        # Reuse the existing configured screen/theme/output metadata when
        # possible, but make the selected core the active overlay theme.
        screen = self._screen
        output_metadata = self._output_metadata
        size_percent = self._size_percent
        try:
            self.configure(screen=screen, theme=core_theme,
                           size_percent=size_percent,
                           output_metadata=output_metadata,
                           display_mode="always_large",
                           small_position=self._small_position)
        except Exception:
            pass

        self._set_state("PREVIEW")
        duration = max(1, int(duration_ms))
        self._preview_timer.setInterval(duration)
        self._preview_timer.start()
        return True

    # Compatibility aliases for callers/tests that use other names.
    def preview_core_theme(self, *args, **kwargs):
        return self.preview_core(*args, **kwargs)

    def show_core_preview(self, *args, **kwargs):
        return self.preview_core(*args, **kwargs)

    def preview(self, *args, **kwargs):
        return self.preview_core(*args, **kwargs)

    def _cancel_preview(self, keep_state: bool = True) -> None:
        self._preview_timer.stop()
        self._preview_active = False
        self._preview_core = None

    def _finish_preview(self) -> None:
        if not self._preview_active:
            return
        # F9/voice activity may have taken over; do not hide that.
        if self._state != "PREVIEW":
            self._cancel_preview()
            return
        self._cancel_preview()
        self._set_state("HIDDEN")

    def set_display_mode(self, mode: str, position: Optional[str] = None) -> None:
        self._display_mode = str(mode or "always_large")
        if position is not None:
            self._small_position = str(position)
        try:
            self.configure(self._screen, self._theme, self._size_percent,
                           output_metadata=self._output_metadata,
                           display_mode=self._display_mode,
                           small_position=self._small_position)
        except Exception:
            pass

    def set_small_position(self, position: str) -> None:
        self._small_position = str(position or "bottom_right")
        try:
            self.configure(self._screen, self._theme, self._size_percent,
                           output_metadata=self._output_metadata,
                           display_mode=self._display_mode,
                           small_position=self._small_position)
        except Exception:
            pass

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        self._cancel_preview()
        self._reset()
        self._state = "HIDDEN"
        self._overlay.set_state("HIDDEN")
        if self._hud is not None:
            self._hud.shutdown()
        self._overlay.shutdown()

    # -- internals -----------------------------------------------------------

    def _handle_idle(self) -> None:
        if not self._interaction:
            self._set_state("HIDDEN")
            return
        if self._seen_speech or self._engine_progress:
            self._finish("turn complete")
            return
        if self._awaiting_engine:
            # Transient IDLE sent by the PTT controller on key release.
            # Keep the overlay visible and refresh the safety watchdog.
            self._watchdog.start()
            self._set_state("PROCESSING")
            return
        self._finish("idle")

    def _handle_error(self, message: str) -> None:
        self._reset()
        self._set_state("HIDDEN")
        from jarvis.debug import debug_log

        debug_log(f"voice HUD hidden: {message}", "voice_hud")

    def _finish(self, reason: str) -> None:
        self._reset()
        self._set_state("HIDDEN")
        from jarvis.debug import debug_log

        debug_log(f"voice HUD hidden: {reason}", "voice_hud")

    def _reset(self) -> None:
        self._interaction = False
        self._awaiting_engine = False
        self._seen_speech = False
        self._engine_progress = False
        self._watchdog.stop()

    def _set_state(self, state: str) -> None:
        if self._state == state:
            return
        self._state = state
        self._overlay.set_state(state)
        self.state_changed.emit(state)

    def _on_watchdog(self) -> None:
        if self._seen_speech or self._engine_progress:
            # Should be impossible: those states cancel the watchdog. Keep
            # the HUD alive rather than guessing a speech duration.
            return
        self._finish("engine watchdog timeout")