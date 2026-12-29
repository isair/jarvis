"""Standalone global Energy Core HUD overlay process.

This process owns only the overlay window and the original AICoreWidget. The
desktop app/tray owns PTT, STT, TTS, the planner and the voice pipeline; it
commands this process over stdin/stdout using line-delimited JSON. The overlay
process therefore keeps working when the main Jarvis window is minimised,
hidden or closed, while the app/tray stays alive.

X11: a full-screen transparent, click-through, always-on-top window.
Wayland: the same window is configured by the native LayerShellQt helper
(voice_hud_wayland.py). If the helper is unavailable, the process exits with
an error rather than falling back to an ordinary window.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from typing import Any, Optional

from PyQt6.QtCore import QObject, QTimer, pyqtSignal
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QApplication

from desktop_app.voice_hud_wayland import apply_layer_shell, helper_available
from desktop_app.voice_hud_widget import VoiceHUD


def _overlay_log(message: str) -> None:
    """Write a diagnostic line for the HUD overlay to stderr (captured by the
    desktop app's IPC reader and forwarded to debug_log)."""
    try:
        sys.stderr.write("voice-hud: " + message + "\n")
        sys.stderr.flush()
    except Exception:
        pass


class _CommandBridge(QObject):
    # Delivered to the GUI thread with a queued connection, so the stdin
    # reader thread never touches widgets.
    command = pyqtSignal(object)


class OverlayServer(QObject):
    def __init__(self, hud: VoiceHUD, status_file: Optional[str] = None, parent=None):
        super().__init__(parent)
        self._hud = hud
        self._status_file = status_file
        self._bridge = _CommandBridge(self)
        self._bridge.command.connect(self._dispatch)
        self._reader = threading.Thread(target=self._read_stdin, daemon=True)
        self._reader.start()

    def _read_stdin(self) -> None:
        try:
            for line in sys.stdin:
                self._bridge.command.emit(line)
        except Exception:
            pass
        # EOF (parent closed stdin / shut down): leave the event loop.
        self._bridge.command.emit(None)

    def _send(self, payload: dict[str, Any]) -> None:
        try:
            sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        except Exception:
            pass

    def _log(self, message: str) -> None:
        try:
            sys.stderr.write(message + "\n")
            sys.stderr.flush()
        except Exception:
            pass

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
            self._log(f"voice-hud: invalid JSON command: {line[:120]}")
            return
        if not isinstance(message, dict):
            return
        try:
            self._handle(message)
        except Exception as exc:
            _overlay_log(f"command {message.get('cmd')!r} failed: {exc!r}")

    def _handle(self, payload: dict[str, Any]) -> None:
        command = str(payload.get("cmd", ""))
        request_id = payload.get("id")
        if command == "ping":
            self._send({"ok": True, "id": request_id, "cmd": "pong"})
            return
        if command == "configure":
            self._configure(payload)
            return
        if command == "state":
            state = str(payload.get("state", "HIDDEN")).upper()
            previous = self._hud.state
            self._hud.set_state(state)
            if state != previous:
                _overlay_log(f"state {previous}->{state} "
                             f"overlay_visible={self._hud.isVisible()} "
                             f"core_visible={self._hud.core.isVisible()} "
                             f"geom={self._hud.geometry().getRect()} "
                             f"core={self._hud.core.size().width()}x"
                             f"{self._hud.core.size().height()}")
            # When hiding, ensure the overlay surface is actually hidden so
            # the status reflects the final state immediately. The core fade
            # is cosmetic; the overlay is hidden deterministically.
            if state == "HIDDEN":
                self._hud._finish_hide()
            self._write_status()
            self._send({"ok": True, "id": request_id, "cmd": "state", "state": state})
            return
        if command in ("stop", "shutdown"):
            self._send({"ok": True, "id": request_id, "cmd": "stop"})
            QTimer.singleShot(0, QApplication.quit)
            return
        self._send({"ok": False, "id": request_id, "cmd": "error",
                    "error": f"unknown command: {command}"})

    def _configure(self, payload: dict[str, Any]) -> None:
        screen = payload.get("screen")
        theme = payload.get("theme")
        size = payload.get("size_percent")
        if theme is not None:
            self._hud.set_core_theme(str(theme))
        if size is not None:
            self._hud.set_size_percent(int(size))
        # X11: prepare the target geometry but stay hidden until the voice
        # state arrives. Wayland: the layer-shell helper needs a mapped
        # QWindow, so show and attach the layer in the next event-loop turn.
        self._hud.prepare_screen(screen)
        _overlay_log(f"configure screen={screen!r} theme={theme!r} "
                     f"size_percent={size!r} platform={QGuiApplication.platformName()} "
                     f"geom={self._hud.geometry().getRect()}")
        if "wayland" in QGuiApplication.platformName().lower():
            # Show the transparent surface first, but keep the core hidden
            # until layer-shell is attached; this avoids an ordinary-window
            # frame with the core visible.
            self._hud.set_wayland_layer_ready(False)
            self._hud.show_for_screen(screen, show_core=False)
            QTimer.singleShot(0, lambda: self._apply_wayland(payload))
        else:
            self._write_status()
            self._send({"ok": True, "id": payload.get("id"), "cmd": "configure",
                        "screen": getattr(self._hud.screen, "name", lambda: None)()})

    def _write_status(self) -> None:
        if not self._status_file:
            return
        try:
            import json
            from pathlib import Path

            screen = self._hud.screen
            payload = {
                "state": self._hud.state,
                "visible": self._hud.isVisible(),
                "theme": self._hud.core.core_theme_name,
                "size": [self._hud.core.width(), self._hud.core.height()],
                "screen": screen.name() if screen is not None else None,
                "platform": QGuiApplication.platformName(),
            }
            path = Path(self._status_file)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(path)
        except Exception:
            pass

    def _apply_wayland(self, payload: dict[str, Any]) -> None:
        ok = apply_layer_shell(self._hud)
        _overlay_log(f"layer-shell attach result={ok}")
        if not ok:
            self._hud.set_wayland_layer_ready(False)
            self._hud.shutdown()
            self._send({"ok": False, "id": payload.get("id"), "cmd": "error",
                        "error": "Wayland layer-shell helper unavailable or failed; "
                                 "refusing to show an ordinary window"})
            QTimer.singleShot(0, QApplication.quit)
            return
        self._hud.set_wayland_layer_ready(True)
        # True click-through: ask the native Wayland surface for an empty
        # input region so the HUD never intercepts pointer events.
        self._hud.enable_wayland_click_through()
        try:
            from desktop_app.voice_hud_wayland import set_input_region_empty

            if set_input_region_empty(self._hud.windowHandle()):
                _overlay_log("layer-shell input region set to empty (click-through)")
                self._hud._click_through = True
            else:
                _overlay_log("input-region helper unavailable; relying on "
                             "Qt input-transparent flag + keyboard-interactivity None")
                self._hud._click_through = False
        except Exception as exc:
            _overlay_log(f"input-region setup failed: {exc!r}")
        self._write_status()
        self._send({"ok": True, "id": payload.get("id"), "cmd": "configure",
                    "screen": getattr(self._hud.screen, "name", lambda: None)()})

    def shutdown(self) -> None:
        self._hud.shutdown()


def wayland_support_error() -> Optional[str]:
    """Return a clear error when Wayland cannot use the layer-shell helper."""
    if "wayland" in QGuiApplication.platformName().lower() and not helper_available():
        return (
            "Wayland layer-shell helper not found; refusing to show an ordinary "
            "window. Build tools/layershell_helper or set JARVIS_LAYERSHELL_LIB."
        )
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Jarvis global Energy Core HUD")
    parser.add_argument("--screen", default=None, help="target QScreen name")
    parser.add_argument("--theme", default=None, help="selected core theme key")
    parser.add_argument("--size-percent", type=int, default=65)
    parser.add_argument("--status-file", default=None)
    args = parser.parse_args()

    app = QApplication(sys.argv)
    app.setApplicationName("jarvis-voice-hud-overlay")

    hud = VoiceHUD(size_percent=args.size_percent)
    if args.theme:
        hud.set_core_theme(args.theme)
    _overlay_log(f"created core={type(hud.core).__name__} "
                 f"parent_ok={hud.core.parent() is hud} "
                 f"theme={hud.core.core_theme_name}")

    if wayland_support_error() is not None:
        _overlay_log("startup aborted: " + wayland_support_error())
        try:
            from desktop_app.voice_hud_wayland import helper_search_paths

            _overlay_log("searched paths: " + ", ".join(helper_search_paths()))
        except Exception:
            pass
        return 2
    if "wayland" in QGuiApplication.platformName().lower():
        # Keep the core hidden until the layer-shell helper attaches.
        hud.set_wayland_layer_ready(False)

    server = OverlayServer(hud, status_file=args.status_file)
    screen_name = None
    try:
        screen = hud._current_screen()
        if screen is not None:
            screen_name = screen.name()
    except Exception:
        pass
    # READY is consumed by the desktop app before it sends configure.
    _overlay_log(f"ready platform={QGuiApplication.platformName()} "
                 f"screen={screen_name!r} size_percent={hud._size_percent}")
    print(json.dumps({
        "ready": True,
        "platform": QGuiApplication.platformName(),
        "wayland": "wayland" in QGuiApplication.platformName().lower(),
        "screen": screen_name,
        "theme": hud._theme,
        "size_percent": hud._size_percent,
    }, separators=(",", ":")))
    sys.stdout.flush()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())