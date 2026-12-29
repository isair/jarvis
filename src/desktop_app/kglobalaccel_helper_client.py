"""Client for the native KGlobalAccel hold-to-talk helper.

The helper is a small C++/KF6 process that registers a global QAction and
writes JSON Lines on stdout:

    {"event":"ready", "shortcut":"F9", "component":"...", "action":"..."}
    {"event":"press"}
    {"event":"release"}

This client waits for the ready line before reporting success, captures stderr
for diagnostics, forwards press/release to the PTT callbacks, and reports
unexpected helper exits through ``on_disconnect``. It never opens a microphone
and never creates a second capture path.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from typing import Callable, Optional

try:
    from jarvis.debug import debug_log
except Exception:  # direct/host use without the Jarvis package
    def debug_log(message: str, category: str = "debug") -> None:
        print(f"[{category}] {message}", file=sys.stderr)


class KGlobalAccelHelperClient:
    def __init__(
        self,
        executable: str,
        on_press: Callable[[], None],
        on_release: Callable[[], None],
        on_disconnect: Optional[Callable[[str], None]] = None,
        ready_timeout: float = 5.0,
    ):
        self.executable = executable
        self._on_press = on_press
        self._on_release = on_release
        self._on_disconnect = on_disconnect
        self._ready_timeout = max(0.5, float(ready_timeout))
        self._process: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._active = False
        self._ready = threading.Event()
        self._ready_info: dict[str, object] = {}
        self._stderr_lines: list[str] = []
        self._stop = threading.Event()

    @property
    def active(self) -> bool:
        return self._active

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    @property
    def details(self) -> dict[str, object]:
        return dict(self._ready_info)

    def _log(self, message: str) -> None:
        timestamp = datetime.now().isoformat(timespec="milliseconds")
        debug_log(f"[PTT-KEY] {timestamp} {message}", "ptt")

    def start(self, key: Optional[str] = None) -> tuple[bool, str]:
        if not os.path.isfile(self.executable) or not os.access(self.executable, os.X_OK):
            return False, f"helper not executable: {self.executable}"
        cmd = [self.executable]
        if key:
            cmd.append(str(key))
        try:
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except Exception as exc:
            return False, f"helper start failed: {exc}"

        self._log(f"helper start path={self.executable} key={key or '<default>'}")
        self._active = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._thread.start()
        self._stderr_thread.start()

        deadline = time.monotonic() + self._ready_timeout
        while time.monotonic() < deadline:
            if self._ready.wait(0.1):
                self._log(f"helper ready details={self._ready_info}")
                return True, self._ready_reason()
            if self._process.poll() is not None:
                # Give the reader a moment to flush the stderr tail.
                time.sleep(0.1)
                return False, self._failure_reason()
        self._stop_process()
        return False, self._failure_reason()

    def _ready_reason(self) -> str:
        shortcut = self._ready_info.get("shortcut", "the configured key")
        component = self._ready_info.get("component", "jarvis-kglobalaccel-helper")
        action = self._ready_info.get("action", "jarvis_ptt")
        actual = self._ready_info.get("actual", shortcut)
        key_code = self._ready_info.get("key_code", "")
        match = self._ready_info.get("match", True)
        return (
            "native KGlobalAccel helper ready "
            f"(component={component}, action={action}, shortcut={shortcut}, "
            f"actual={actual}, key_code={key_code}, match={match})"
        )

    def _failure_reason(self) -> str:
        tail = "\n".join(line for line in self._stderr_lines[-8:] if line.strip())
        reason = "helper did not become ready"
        if tail:
            reason = f"{reason}: {tail}"
        return reason

    def _read_stderr(self) -> None:
        assert self._process and self._process.stderr
        try:
            for line in self._process.stderr:
                if self._stop.is_set():
                    break
                line = line.rstrip("\n")
                if line:
                    with self._lock:
                        self._stderr_lines.append(line)
                    self._log(f"helper stderr: {line}")
        except Exception:
            pass

    def _read_loop(self) -> None:
        assert self._process and self._process.stdout
        try:
            for line in self._process.stdout:
                if self._stop.is_set():
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except Exception:
                    continue
                kind = event.get("event")
                if kind == "ready":
                    with self._lock:
                        self._ready_info.update(
                            {k: v for k, v in event.items() if k != "event"}
                        )
                    self._log(f"helper ready event: {line}")
                    self._ready.set()
                elif kind == "press":
                    self._log(f"helper event=press line={line}")
                    self._on_press()
                elif kind == "release":
                    self._log(f"helper event=release line={line}")
                    self._on_release()
                # Unknown events are ignored so future helper events do not
                # accidentally start or stop recording.
        except Exception as exc:
            with self._lock:
                self._stderr_lines.append(f"stdout reader error: {exc}")
        finally:
            with self._lock:
                self._active = False
            if self._ready.is_set() and not self._stop.is_set():
                # The helper exited after it was registered. Stop any active
                # recording and report it instead of leaving a hanging state.
                self._log("helper exited/disconnected after ready")
                try:
                    if self._on_disconnect is not None:
                        self._on_disconnect("KGlobalAccel helper exited")
                except Exception:
                    pass
            try:
                self._stop_process()
            except Exception:
                pass

    def _stop_process(self) -> None:
        if self._process is None:
            return
        try:
            self._process.terminate()
            self._process.wait(timeout=2)
        except Exception:
            try:
                self._process.kill()
                self._process.wait(timeout=1)
            except Exception:
                pass

    def stop(self) -> None:
        self._log("helper stop requested")
        self._stop.set()
        self._stop_process()
        with self._lock:
            self._active = False