"""IPC transport and controller adapters for the standalone HUD overlay.

Production uses ``IPCOverlay``: a separate overlay process hosts the original
AICoreWidget and receives line-delimited JSON commands on stdin. This keeps the
HUD independent of the main Jarvis window and its widget lifecycle. Tests can
use ``InProcessOverlay`` with the same widget for the state machine.

Locking note: command writes are serialised with ``_write_lock`` while response
waiting happens without holding the process state lock. Waiting while holding
that lock could deadlock the stdout reader if it needed to flush pending
commands, so ``configure``/``set_state`` release the lock before waiting.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Optional


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _log(message: str) -> None:
    try:
        from jarvis.debug import debug_log

        debug_log(message, "voice_hud")
    except Exception:
        pass


def _voice_debug_enabled() -> bool:
    try:
        from jarvis.config import is_voice_debug_enabled

        return bool(is_voice_debug_enabled())
    except Exception:
        return False


def _stderr_warn(message: str) -> None:
    """Emit a user-visible warning when voice debug is enabled (the app
    suppresses debug output in normal runs)."""
    if not _voice_debug_enabled():
        return
    try:
        sys.stderr.write(message + "\n")
        sys.stderr.flush()
    except Exception:
        pass


class OverlayProcess:
    """Launches and talks to voice_hud_overlay.py over stdin/stdout."""

    def __init__(self, size_percent: int = 65, startup_timeout: float = 8.0,
                 status_file: Optional[str] = None):
        self._status_file = status_file
        self._size_percent = max(1, min(100, int(size_percent)))
        self._startup_timeout = float(startup_timeout)
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._ready = threading.Event()
        self._responses: queue.Queue = queue.Queue()
        self._pending: list[dict] = []
        self._screen: Optional[str] = None
        self._output_metadata = None
        self._theme: Optional[str] = None
        self._last_error = ""
        self._restart_at = 0.0
        self._start_failures = 0
        self._last_failure_logged = 0.0

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def ready(self) -> bool:
        return self._ready.is_set() and self._proc is not None and self._proc.poll() is None

    @property
    def pid(self) -> Optional[int]:
        return self._proc.pid if self._proc is not None and self._proc.poll() is None else None

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _note_start_failure(self, reason: str) -> None:
        """Log a clear one-line reason (throttled) for a failed overlay start."""
        now = time.monotonic()
        self._start_failures += 1
        if now - self._last_failure_logged >= 5.0:
            self._last_failure_logged = now
            message = (f"overlay not visible: {reason} "
                       f"(attempt {self._start_failures})")
            _log(message)
            _stderr_warn(
                "voice-hud: " + message + " "
                "The Energy Core HUD will stay hidden until the overlay can "
                "start (on Wayland build tools/layershell_helper or set "
                "JARVIS_LAYERSHELL_LIB; on X11 check the display)."
            )

    def _env(self) -> dict[str, str]:
        env = os.environ.copy()
        src = str(Path(__file__).resolve().parents[1])  # .../src
        old = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = src + (os.pathsep + old if old else "")
        return env

    def _launch_locked(self) -> bool:
        """Must be called with self._lock held."""
        if self._proc is not None and self._proc.poll() is None:
            return True
        if time.monotonic() < self._restart_at:
            return False
        cmd = [
            sys.executable,
            "-m",
            "desktop_app.voice_hud_overlay",
            "--size-percent",
            str(self._size_percent),
        ]
        if self._screen:
            cmd.extend(["--screen", self._screen])
        if self._theme:
            cmd.extend(["--theme", self._theme])
        if self._status_file:
            cmd.extend(["--status-file", self._status_file])
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=self._env(),
                cwd=str(_repo_root()),
            )
        except Exception as exc:
            self._last_error = f"could not start overlay: {exc}"
            self._proc = None
            return False
        self._ready.clear()
        self._last_error = ""
        _log(f"overlay process started pid={self._proc.pid} "
             f"cmd={' '.join(cmd[1:])}")
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        return True

    def _read_stdout(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if proc is not self._proc:
                    return
                if msg.get("ready"):
                    _log(f"overlay ready pid={proc.pid} platform={msg.get('platform')} "
                         f"wayland={msg.get('wayland')} screen={msg.get('screen')}")
                    self._ready.set()
                    self._flush_pending()
                else:
                    if msg.get("cmd") == "error" or msg.get("ok") is False:
                        _log(f"overlay response error: {msg}")
                    self._responses.put(msg)
        except Exception:
            pass
        if proc is self._proc:
            self._ready.clear()

    def _read_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                text = line.rstrip()
                if not text:
                    continue
                if proc is self._proc:
                    self._last_error = text
                    _log(f"overlay stderr: {text}")
        except Exception:
            pass

    def _ensure_process_locked(self) -> bool:
        """Ensure a process exists (not necessarily READY).

        Must be called with self._lock held. Dead processes are reaped and
        restarted; failed startups back off for two seconds so a missing
        Wayland helper is not respawned on every key press.
        """
        if self.ready:
            return True
        if self._proc is not None and self._proc.poll() is not None:
            try:
                self._proc.wait(timeout=0.5)
            except Exception:
                pass
            self._proc = None
        if self._proc is None:
            if time.monotonic() < self._restart_at:
                return False
            if not self._launch_locked():
                self._restart_at = time.monotonic() + 2.0
                return False
        return True

    def _flush_pending(self) -> None:
        with self._lock:
            pending, self._pending = self._pending, []
        for payload in pending:
            self._send(payload, wait=False)

    def _send(self, payload: dict, wait: bool = True, timeout: float = 2.0) -> bool:
        with self._write_lock:
            if self._proc is None or self._proc.poll() is not None:
                self._last_error = "overlay is not running"
                return False
            payload = dict(payload)
            payload["id"] = uuid.uuid4().hex
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
                self._proc.stdin.flush()
            except Exception as exc:
                self._last_error = f"overlay write failed: {exc}"
                return False
        if not wait:
            return True
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                msg = self._responses.get(timeout=max(0.01, deadline - time.monotonic()))
            except queue.Empty:
                break
            if msg.get("id") == payload["id"]:
                return bool(msg.get("ok"))
        return False

    def start_async(self, screen: Optional[str] = None, theme: Optional[str] = None) -> bool:
        """Launch without blocking; configure/state calls before READY queue."""
        with self._lock:
            if screen is not None:
                self._screen = screen
            if theme is not None:
                self._theme = theme
            return self._launch_locked()

    def _wait_ready(self, timeout: float) -> bool:
        """Wait for READY, aborting early if the process dies.

        Prevents a failing Wayland helper (the overlay exits immediately) from
        blocking the GUI for the full timeout on every F9 press.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.ready:
                return True
            proc = self._proc
            if proc is None or proc.poll() is not None:
                self._restart_at = max(self._restart_at, time.monotonic() + 1.0)
                return False
            time.sleep(0.02)
        return self.ready

    def configure(self, screen: Optional[str] = None, theme: Optional[str] = None,
                  size_percent: Optional[int] = None,
                  output_metadata=None, display_mode=None, small_position=None,
                  small_size_percent=None) -> bool:
        with self._lock:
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
            if not self._ensure_process_locked():
                self._last_error = self._last_error or "overlay did not become ready"
                self._note_start_failure(self._last_error)
                return False
        if not self._wait_ready(timeout=3.0):
            self._last_error = self._last_error or "overlay did not become ready"
            self._note_start_failure(self._last_error)
            return False
        payload = {
            "cmd": "configure",
            "screen": self._screen,
            "theme": self._theme,
            "size_percent": self._size_percent,
            "display_mode": getattr(self, "_display_mode", "always_large"),
            "small_position": getattr(self, "_small_position", "bottom_right"),
        }
        if self._output_metadata is not None:
            payload.update(self._output_metadata.as_header())
        ok = self._send(payload, wait=True, timeout=3.0)
        if not ok:
            self._note_start_failure(
                self._last_error or "overlay configure failed"
            )
        else:
            _log(f"overlay configure ok screen={self._screen} "
                 f"theme={self._theme} size_percent={self._size_percent}")
        return ok

    def set_state(self, state: str) -> bool:
        state = str(state).upper()
        with self._lock:
            if not self.ready:
                if not self._ensure_process_locked():
                    self._note_start_failure(
                        self._last_error or "overlay process failed to start"
                    )
                    self._pending.append({"cmd": "state", "state": state})
                    return False
        if not self._ready.wait(timeout=0.5):
            # Starting up: queue the state so it applies once READY arrives.
            if self._proc is None or self._proc.poll() is not None:
                self._restart_at = max(self._restart_at, time.monotonic() + 1.0)
                self._note_start_failure(
                    self._last_error or "overlay exited before ready"
                )
                self._pending.append({"cmd": "state", "state": state})
                return False
            self._pending.append({"cmd": "state", "state": state})
            _log(f"overlay state queued until ready: {state}")
            return True
        ok = self._send({"cmd": "state", "state": state}, wait=False)
        _log(f"overlay state sent: {state} ok={ok}")
        return ok

    def shutdown(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._ready.clear()
            self._pending.clear()
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


class IPCOverlay:
    def __init__(self, size_percent: int = 65, status_file: Optional[str] = None):
        self._proc = OverlayProcess(size_percent=size_percent, status_file=status_file)

    @property
    def pid(self) -> Optional[int]:
        return self._proc.pid

    @property
    def is_alive(self) -> bool:
        return self._proc.is_alive

    @property
    def last_error(self) -> str:
        return self._proc.last_error

    def configure(self, screen=None, theme=None, size_percent=None,
                  output_metadata=None, display_mode=None, small_position=None,
                  small_size_percent=None) -> bool:
        return self._proc.configure(screen=screen, theme=theme,
                                    size_percent=size_percent,
                                    output_metadata=output_metadata,
                                    display_mode=display_mode,
                                    small_position=small_position,
                                    small_size_percent=small_size_percent)

    def set_state(self, state: str) -> bool:
        return self._proc.set_state(state)

    def shutdown(self) -> None:
        self._proc.shutdown()


class InProcessOverlay:
    """Test/debug transport that keeps the HUD in the current process."""

    def __init__(self, hud):
        from desktop_app.voice_hud_widget import VoiceHUD

        self._hud = hud if isinstance(hud, VoiceHUD) else VoiceHUD()
        self._screen = None
        self._theme = None

    def configure(self, screen=None, theme=None, size_percent=None,
                  output_metadata=None, display_mode=None, small_position=None,
                  small_size_percent=None) -> bool:
        if theme is not None:
            self._hud.set_core_theme(str(theme))
        if size_percent is not None:
            self._hud.set_size_percent(int(size_percent))
        if screen is not None:
            self._hud.show_for_screen(screen)
        elif self._hud.isVisible():
            self._hud._layout_core()
        return True

    def set_state(self, state: str) -> bool:
        if str(state).upper() == "HIDDEN":
            self._hud.set_state("HIDDEN")
            return True
        if not self._hud.isVisible():
            self._hud.show_for_current_screen()
        self._hud.set_state(state)
        return True

    def shutdown(self) -> None:
        self._hud.shutdown()