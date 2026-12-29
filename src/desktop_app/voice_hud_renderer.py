"""Headless renderer for the native KWin reactor effect.

The KWin effect draws into the compositor and must not own a Qt widget. This
process keeps the original :class:`ReaktorCoreWidget` (the same class used by
EnergyCoreWindow) in an offscreen Qt process, renders it to a small image and
publishes that image plus a JSON header through shared memory. The KWin effect
reads the handoff and draws the reactor as a desktop visual effect.

There is no window, no input region and no compositing surface in this
process. The only visible output is produced by KWin from the published image.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from typing import Any, Optional

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QObject, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QGuiApplication, QImage, QPainter
from PyQt6.QtWidgets import QApplication

from desktop_app import voice_hud_shared
from desktop_app import voice_hud_output
from desktop_app.reaktor_core_widget import ReaktorCoreWidget

VISIBLE_STATES = {"LISTENING", "PROCESSING", "SPEAKING", "PREVIEW"}
HIDDEN_STATES = {"HIDDEN", "ERROR"}


def _screen_by_name(name: Optional[str]):
    if not name:
        return None
    for screen in QGuiApplication.screens():
        if screen.name() == name:
            return screen
    return None


class _CommandBridge(QObject):
    command = pyqtSignal(object)


class VoiceHUDRenderer:
    def __init__(self, size_percent: int = 65, screen: Optional[str] = None,
                 theme: Optional[str] = None,
                 output_metadata: Optional[voice_hud_output.OutputMetadata] = None,
                 display_mode: str = "always_large",
                 small_position: str = "bottom_right"):
        self._size_percent = max(1, min(100, int(size_percent)))
        self._requested_screen = screen
        self._theme = theme
        self._output_metadata = output_metadata
        self._display_mode = str(display_mode or "always_large")
        self._small_position = str(small_position or "bottom_right")
        # Animated geometry state. The renderer owns the smooth transition so
        # the KWin effect simply draws the latest published rectangle.
        self._base_core_size = 0
        self._base_core_x = 0
        self._base_core_y = 0
        self._current_core_x = 0
        self._current_core_y = 0
        self._current_core_size = 0
        self._target_core_x = 0
        self._target_core_y = 0
        self._target_core_size = 0
        self._anim_from = (0, 0, 0)
        self._anim_to = (0, 0, 0)
        self._anim_start = 0.0
        self._anim_duration = 0.5
        self._animating = False
        self._screen = None
        self._core: Optional[ReaktorCoreWidget] = None
        self._frame: Optional[QImage] = None
        self._core_size = 0
        self._core_x = 0
        self._core_y = 0
        self._screen_width = 0
        self._screen_height = 0
        self._logical_width = 0
        self._logical_height = 0
        self._dpr = 1.0
        self._state = "HIDDEN"
        self._fade = 0.0
        self._fade_target = 0.0
        self._seq = 0
        self._last_tick = time.monotonic()
        self._timer = QTimer()
        self._timer.setInterval(32)  # ~30 fps, matches the reactor's own timer
        self._timer.timeout.connect(self._tick)
        self._bridge = _CommandBridge()
        self._bridge.command.connect(self._dispatch)

    # -- setup ------------------------------------------------------------

    def _resolve_screen(self):
        if self._requested_screen and self._output_metadata is None:
            screen = _screen_by_name(self._requested_screen)
            if screen is not None:
                return screen
        # The offscreen Qt screen is virtual; it is still used to host the
        # QImage/QWidget rendering, but its dimensions must not be published
        # when real output metadata is provided.
        try:
            return QGuiApplication.screenAt(QGuiApplication.primaryScreen().geometry().center())
        except Exception:
            return QGuiApplication.primaryScreen()

    def _compute_layout(self, screen) -> None:
        self._screen = screen
        meta = self._output_metadata
        if meta is not None:
            # Use the same physical-pixel layout the KWin effect expects: the
            # core rectangle is in output pixel coordinates and the frame is
            # rendered at the core size. The offscreen Qt screen is a virtual
            # screen (typically 800x800) and must not drive the geometry.
            self._screen_width = int(meta.pixel_width)
            self._screen_height = int(meta.pixel_height)
            self._logical_width = int(meta.logical_width or round(meta.pixel_width / meta.dpr))
            self._logical_height = int(meta.logical_height or round(meta.pixel_height / meta.dpr))
            self._dpr = float(meta.dpr or 1.0)
            side_physical = int(self._screen_height * self._size_percent / 100.0)
            side_physical = max(1, min(side_physical, self._screen_width, self._screen_height))
            self._core_size = side_physical
            self._core_x = (self._screen_width - side_physical) // 2
            self._core_y = (self._screen_height - side_physical) // 2
            self._base_core_size = self._core_size
            self._base_core_x = self._core_x
            self._base_core_y = self._core_y
            self._current_core_size = self._core_size
            self._current_core_x = self._core_x
            self._current_core_y = self._core_y
            self._target_core_size = self._core_size
            self._target_core_x = self._core_x
            self._target_core_y = self._core_y
            return

        full = screen.geometry()
        available = screen.availableGeometry()
        dpr = float(screen.devicePixelRatio() or 1.0)
        side_logical = int(available.height() * self._size_percent / 100.0)
        side_logical = max(1, min(side_logical, available.width(), available.height()))
        side_physical = max(1, int(round(side_logical * dpr)))
        self._core_size = side_physical
        self._core_x = int(round(
            (full.left() + (available.width() - side_logical) // 2 - full.left()) * dpr
        ))
        self._core_y = int(round(
            (full.top() + (available.height() - side_logical) // 2 - full.top()) * dpr
        ))
        self._screen_width = int(round(full.width() * dpr))
        self._screen_height = int(round(full.height() * dpr))
        self._logical_width = full.width()
        self._logical_height = full.height()
        self._dpr = dpr
        self._base_core_size = self._core_size
        self._base_core_x = self._core_x
        self._base_core_y = self._core_y
        self._current_core_size = self._core_size
        self._current_core_x = self._core_x
        self._current_core_y = self._core_y
        self._target_core_size = self._core_size
        self._target_core_x = self._core_x
        self._target_core_y = self._core_y

    def _ensure_core(self) -> None:
        if self._core is None:
            self._core = ReaktorCoreWidget(core_theme=self._theme or "classic_amber")
            self._core.setMinimumSize(0, 0)
            self._core.setSizePolicy(
                self._core.sizePolicy().Policy.Ignored,
                self._core.sizePolicy().Policy.Ignored,
            )
            self._core.ensurePolished()
        if self._theme:
            self._core.apply_core_theme(self._theme)
        if self._frame is None or self._frame.size() != (self._core_size, self._core_size):
            self._frame = QImage(self._core_size, self._core_size,
                                 QImage.Format.Format_ARGB32_Premultiplied)
            self._frame.fill(Qt.GlobalColor.transparent)
        self._core.setFixedSize(self._core_size, self._core_size)

    def _prepare(self) -> None:
        screen = self._resolve_screen()
        if screen is None:
            raise RuntimeError("no available screen")
        self._compute_layout(screen)
        self._ensure_core()
        self._write_header(visible=False, opacity=0.0)

    # -- rendering ---------------------------------------------------------

    def _render_core(self) -> None:
        if self._frame is None or self._core is None:
            return
        self._frame.fill(Qt.GlobalColor.transparent)
        # The original widget paint path is used unchanged. It paints only
        # reactor art (no background fill) and honours the theme/state.
        self._core.render(self._frame)

    def _published_screen_name(self) -> Optional[str]:
        if self._output_metadata is not None:
            return self._output_metadata.name
        try:
            from PyQt6.QtGui import QGuiApplication

            if QGuiApplication.platformName() == "offscreen":
                # The virtual offscreen screen is never a real desktop output.
                return None
        except Exception:
            pass
        return self._screen.name() if self._screen is not None else None

    def _write_header(self, visible: bool, opacity: float) -> None:
        if self._core is None:
            return
        header = {
            "seq": self._seq,
            "width": self._core_size,
            "height": self._core_size,
            "format": voice_hud_shared.HEADER_FORMAT,
            "opacity": round(max(0.0, min(1.0, float(opacity))), 5),
            "visible": 1 if visible else 0,
            "state": self._state,
            "theme": self._theme or self._core.core_theme_name,
            "screen": self._published_screen_name(),
            "screen_width": self._screen_width,
            "screen_height": self._screen_height,
            "logical_width": self._logical_width,
            "logical_height": self._logical_height,
            "dpr": round(self._dpr, 4),
            "core_x": self._core_x,
            "core_y": self._core_y,
            "core_size": self._core_size,
            "frame": f"frame.{self._seq}.raw" if self._seq > 0 else "",
            "pid": os.getpid(),
            "updated": round(time.time(), 6),
        }
        voice_hud_shared.write_header(header)

    def _publish(self) -> None:
        if self._frame is None:
            return
        self._seq += 1
        voice_hud_shared.write_frame(self._frame, self._seq)
        voice_hud_shared.cleanup_frames(self._seq, keep=3)
        # The effect keeps drawing while the fade envelope is non-zero, so
        # both the fade-in and the fade-out use the same visible rule.
        visible = self._fade > 0.001
        self._write_header(visible=visible, opacity=self._fade)

    def _target_geometry(self) -> tuple[int, int, int]:
        large = max(1, int(self._base_core_size or self._core_size or 1))
        small = max(128, int(round(large * 0.35)))
        mode = str(self._display_mode or "always_large")
        if mode == "always_small":
            use_small = True
        elif mode == "small_while_thinking" and self._state in ("PROCESSING", "THINKING"):
            use_small = True
        else:
            use_small = False
        size = small if use_small else large
        dpr = float(self._dpr or 1.0)
        margin = max(1, int(round(96.0 * dpr)))
        if use_small and self._small_position == "bottom_left":
            x = margin
        elif use_small:
            x = max(0, self._screen_width - margin - size)
        else:
            x = max(0, (self._screen_width - size) // 2)
        y = (max(0, (self._screen_height - size) // 2) if not use_small
             else max(0, self._screen_height - margin - size))
        return int(x), int(y), int(size)

    def _tick(self) -> None:
        now = time.monotonic()
        dt = min(0.1, max(0.0, now - self._last_tick))
        self._last_tick = now

        tx, ty, tsize = self._target_geometry()
        if (tx, ty, tsize) != (self._target_core_x, self._target_core_y, self._target_core_size):
            self._anim_from = (self._current_core_x, self._current_core_y, self._current_core_size)
            self._anim_to = (tx, ty, tsize)
            self._target_core_x, self._target_core_y, self._target_core_size = tx, ty, tsize
            self._anim_start = now
            self._animating = True
        if self._animating:
            elapsed = now - self._anim_start
            t = min(1.0, elapsed / max(1e-4, self._anim_duration))
            # Ease-in-out (smoothstep).
            eased = t * t * (3.0 - 2.0 * t)
            fx, fy, fs = self._anim_from
            tx, ty, ts = self._anim_to
            self._current_core_x = int(round(fx + (tx - fx) * eased))
            self._current_core_y = int(round(fy + (ty - fy) * eased))
            self._current_core_size = max(1, int(round(fs + (ts - fs) * eased)))
            if t >= 1.0:
                self._animating = False
                self._current_core_x, self._current_core_y, self._current_core_size = tx, ty, ts
        else:
            self._current_core_x, self._current_core_y, self._current_core_size = (
                self._target_core_x, self._target_core_y, self._target_core_size)

        self._core_x = self._current_core_x
        self._core_y = self._current_core_y
        self._core_size = max(1, self._current_core_size)
        if self._core is not None:
            self._core.setFixedSize(self._core_size, self._core_size)
        if self._frame is None or self._frame.size() != (self._core_size, self._core_size):
            self._frame = QImage(self._core_size, self._core_size,
                                 QImage.Format.Format_ARGB32_Premultiplied)
            self._frame.fill(Qt.GlobalColor.transparent)
        if self._fade != self._fade_target:
            step = dt / 0.16  # 160 ms fade
            if self._fade < self._fade_target:
                self._fade = min(self._fade_target, self._fade + step)
            else:
                self._fade = max(self._fade_target, self._fade - step)
        if self._fade > 0.0:
            # Fade-in and fade-out both publish frames; the effect applies
            # the opacity from the header.
            self._render_core()
            self._publish()
        elif self._state in HIDDEN_STATES:
            # Fully hidden: publish the hidden state once and stop the frame
            # work. The effect shows nothing.
            self._write_header(visible=False, opacity=0.0)

    # -- commands ---------------------------------------------------------

    def _dispatch(self, payload) -> None:
        if payload is None:
            QTimer.singleShot(0, QApplication.quit)
            return
        if not isinstance(payload, str):
            return
        line = payload.strip()
        if not line:
            return
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            self._reply({"ok": False, "error": f"invalid JSON: {line[:120]}"})
            return
        if not isinstance(message, dict):
            return
        try:
            self._handle(message, message.get("id"))
        except Exception as exc:
            self._reply({"ok": False, "error": str(exc)}, message.get("id"))

    def _reply(self, payload: dict[str, Any], request_id: Optional[str] = None) -> None:
        if request_id is not None:
            payload = {**payload, "id": request_id}
        try:
            sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        except Exception:
            pass

    def _handle(self, message: dict[str, Any], request_id=None) -> None:
        command = str(message.get("cmd", ""))
        if command == "ping":
            self._reply({"ok": True, "cmd": "pong"}, request_id)
            return
        if command == "configure":
            self._configure(message, request_id)
            return
        if command == "state":
            self._set_state(str(message.get("state", "HIDDEN")).upper())
            self._reply({"ok": True, "cmd": "state", "state": self._state}, request_id)
            return
        if command in ("stop", "shutdown"):
            # Publish the hidden state before exiting so a KWin effect that
            # still has the old header cached does not keep drawing the core.
            self._state = "HIDDEN"
            self._fade_target = 0.0
            self._fade = 0.0
            if self._core is not None:
                self._core.clear_hud_state()
            self._write_header(visible=False, opacity=0.0)
            self._reply({"ok": True, "cmd": "stop"}, request_id)
            QTimer.singleShot(0, QApplication.quit)
            return
        self._reply({"ok": False, "cmd": "error",
                     "error": f"unknown command: {command}"}, request_id)

    def _configure(self, message: dict[str, Any], request_id=None) -> None:
        screen_name = message.get("screen")
        theme = message.get("theme")
        size = message.get("size_percent")
        if size is not None:
            self._size_percent = max(1, min(100, int(size)))
        if theme is not None:
            self._theme = str(theme)
        if screen_name is not None:
            self._requested_screen = str(screen_name)
        display_mode = message.get("display_mode")
        if display_mode is None:
            display_mode = message.get("displayMode")
        if display_mode is not None:
            self._display_mode = str(display_mode)
        small_position = message.get("small_position")
        if small_position is None:
            small_position = message.get("smallPosition")
        if small_position is not None:
            self._small_position = str(small_position)
        metadata = voice_hud_output.metadata_from_mapping(message)
        if metadata is not None:
            self._output_metadata = metadata
            self._requested_screen = metadata.name
        screen = self._resolve_screen()
        if screen is None:
            self._reply({"ok": False, "error": "no screen available"}, request_id)
            return
        self._compute_layout(screen)
        self._ensure_core()
        # Reset animation to the configured target immediately on configure.
        tx, ty, ts = self._target_geometry()
        self._target_core_x, self._target_core_y, self._target_core_size = tx, ty, ts
        self._current_core_x, self._current_core_y, self._current_core_size = tx, ty, ts
        self._core_x, self._core_y, self._core_size = tx, ty, ts
        self._animating = False
        if self._core is not None:
            self._core.setFixedSize(self._core_size, self._core_size)
        self._fade = 0.0 if self._state in HIDDEN_STATES else self._fade
        self._fade_target = 0.0 if self._state in HIDDEN_STATES else 1.0
        if self._state in VISIBLE_STATES:
            self._fade = 0.0
            self._fade_target = 1.0
        self._last_tick = time.monotonic()
        self._timer.start()
        self._write_header(visible=False, opacity=0.0)
        self._reply({
            "ok": True,
            "cmd": "configure",
            "screen": self._published_screen_name(),
            "theme": self._theme,
            "size_percent": self._size_percent,
            "core_size": self._core_size,
            "core_x": self._core_x,
            "core_y": self._core_y,
            "screen_width": self._screen_width,
            "screen_height": self._screen_height,
            "logical_width": self._logical_width,
            "logical_height": self._logical_height,
            "dpr": self._dpr,
            "shared_dir": str(voice_hud_shared.shared_dir()),
        }, request_id)

    def _set_state(self, state: str) -> None:
        state = str(state).upper()
        if state == "PREVIEW":
            self._state = "PREVIEW"
            self._fade_target = 1.0
            if self._core is not None:
                self._core.clear_hud_state()
            if self._fade <= 0.0:
                self._fade = 0.0
            return
        if state in HIDDEN_STATES:
            self._state = "HIDDEN"
            self._fade_target = 0.0
            if self._core is not None:
                self._core.clear_hud_state()
            return
        if state not in VISIBLE_STATES:
            # Unknown states are treated as hidden; the controller only sends
            # the documented voice states.
            self._state = "HIDDEN"
            self._fade_target = 0.0
            if self._core is not None:
                self._core.clear_hud_state()
            return
        self._state = state
        self._fade_target = 1.0
        if self._core is not None:
            self._core.set_hud_state(state)
        if self._fade <= 0.0:
            self._fade = 0.0

    # -- lifecycle --------------------------------------------------------

    def _read_stdin(self) -> None:
        try:
            for line in sys.stdin:
                self._bridge.command.emit(line)
        except Exception:
            pass
        # EOF (parent closed stdin / shut down): leave the event loop.
        self._bridge.command.emit(None)

    def run(self) -> int:
        app = QApplication.instance() or QApplication(sys.argv)
        app.setApplicationName("jarvis-voice-hud-renderer")
        reader = threading.Thread(target=self._read_stdin, daemon=True)
        reader.start()
        self._prepare()
        self._timer.start()
        print(json.dumps({
            "ready": True,
            "platform": QGuiApplication.platformName(),
            "screen": self._published_screen_name(),
            "theme": self._theme,
            "size_percent": self._size_percent,
            "core_size": self._core_size,
            "shared_dir": str(voice_hud_shared.shared_dir()),
        }, separators=(",", ":")), flush=True)
        return app.exec()


def main() -> int:
    parser = argparse.ArgumentParser(description="Jarvis headless reactor renderer")
    parser.add_argument("--screen", default=None)
    parser.add_argument("--theme", default=None)
    parser.add_argument("--size-percent", type=int, default=65)
    parser.add_argument("--output-name", default=None)
    parser.add_argument("--output-width", type=int, default=0)
    parser.add_argument("--output-height", type=int, default=0)
    parser.add_argument("--output-dpr", type=float, default=1.0)
    parser.add_argument("--output-logical-width", type=int, default=0)
    parser.add_argument("--output-logical-height", type=int, default=0)
    parser.add_argument("--display-mode", default=None)
    parser.add_argument("--small-position", default=None)
    args = parser.parse_args()
    output_metadata = None
    if args.output_name and args.output_width > 0 and args.output_height > 0:
        output_metadata = voice_hud_output.OutputMetadata(
            name=args.output_name,
            pixel_width=args.output_width,
            pixel_height=args.output_height,
            dpr=args.output_dpr or 1.0,
            logical_width=args.output_logical_width or round(args.output_width / (args.output_dpr or 1.0)),
            logical_height=args.output_logical_height or round(args.output_height / (args.output_dpr or 1.0)),
        )
    renderer = VoiceHUDRenderer(
        size_percent=args.size_percent,
        screen=args.screen,
        theme=args.theme,
        output_metadata=output_metadata,
        display_mode=args.display_mode or "always_large",
        small_position=args.small_position or "bottom_right",
    )
    return renderer.run()


if __name__ == "__main__":
    raise SystemExit(main())