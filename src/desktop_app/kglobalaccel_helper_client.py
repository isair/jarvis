"""Client for the native KGlobalAccel hold-to-talk helper.

Launches the helper (if built/available), reads JSON Lines from stdout and
forwards press/release events to the PTT callbacks. If the helper cannot be
started, returns False so the caller can use the portal toggle fallback.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from typing import Callable, Optional


class KGlobalAccelHelperClient:
    def __init__(self, executable: str, on_press: Callable[[], None],
                 on_release: Callable[[], None]):
        self.executable = executable
        self._on_press = on_press
        self._on_release = on_release
        self._process: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._active = False
        self._stop = threading.Event()

    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> tuple[bool, str]:
        if not os.path.isfile(self.executable) or not os.access(self.executable, os.X_OK):
            return False, f"helper not executable: {self.executable}"
        try:
            self._process = subprocess.Popen(
                [self.executable],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except Exception as exc:
            return False, f"helper start failed: {exc}"
        self._active = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        return True, "native KGlobalAccel helper started (hold-to-talk)"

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
                    event = json.loads(line).get("event")
                except Exception:
                    continue
                if event == "press":
                    self._on_press()
                elif event == "release":
                    self._on_release()
        except Exception:
            pass
        finally:
            with self._lock:
                self._active = False
            try:
                self._process and self._process.terminate()
            except Exception:
                pass

    def stop(self) -> None:
        self._stop.set()
        if self._process is not None:
            try:
                self._process.terminate()
                self._process.wait(timeout=2)
            except Exception:
                try:
                    self._process.kill()
                except Exception:
                    pass
        self._active = False
