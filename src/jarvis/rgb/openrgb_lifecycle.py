"""Manage the OpenRGB SDK server lifecycle for Jarvis.

Jarvis may either use an already-running OpenRGB server or start and stop its
own Flatpak-backed server. Only a process started by this manager is ever
terminated; a server that was already listening on the SDK port is treated as
external and left alone.
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 6742
DEFAULT_TIMEOUT_SEC = 20.0
DEFAULT_POLL_INTERVAL_SEC = 0.25
DEFAULT_STOP_TIMEOUT_SEC = 5.0
DEFAULT_FLATPAK_CMD = [
    "flatpak", "run", "org.openrgb.OpenRGB", "--server",
]


def default_log_path() -> Path:
    """Return the per-user log path for a managed OpenRGB server."""
    state = os.environ.get("XDG_STATE_HOME")
    base = Path(state) if state else Path.home() / ".local" / "state"
    return base / "jarvis" / "openrgb-server.log"


@dataclass(frozen=True)
class OpenRGBServerStatus:
    """Result of a server readiness check or start attempt."""

    ready: bool
    mode: str  # "managed", "external", "failed", "timeout" or "idle"
    message: str
    pid: Optional[int] = None
    log_path: Optional[Path] = None

    def to_dict(self) -> dict:
        return {
            "ready": self.ready,
            "mode": self.mode,
            "message": self.message,
            "pid": self.pid,
            "log_path": str(self.log_path) if self.log_path else None,
        }


class OpenRGBServerManager:
    """Start, wait for, and stop one OpenRGB SDK server.

    The manager is intentionally small and synchronous: daemon startup is not
    a GUI thread, and the wait is bounded. Concurrent calls are serialized so
    a second initialization cannot start a second server.
    """

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        poll_interval: float = DEFAULT_POLL_INTERVAL_SEC,
        stop_timeout: float = DEFAULT_STOP_TIMEOUT_SEC,
        command: Optional[list[str]] = None,
        log_path: Optional[Path] = None,
    ):
        self.host = host
        self.port = int(port)
        self.timeout = max(0.1, float(timeout))
        self.poll_interval = max(0.01, float(poll_interval))
        self.stop_timeout = max(0.1, float(stop_timeout))
        self._command = list(command) if command else list(DEFAULT_FLATPAK_CMD)
        self._log_path = Path(log_path) if log_path else default_log_path()
        self._lock = threading.Lock()
        self._process: Optional[subprocess.Popen] = None
        self._owns_server = False
        self._log_handle = None
        self._start_count = 0
        self._last_mode = "idle"
        self._last_status: Optional[OpenRGBServerStatus] = None

    @property
    def owns_server(self) -> bool:
        """True when this manager started the server and it is still alive."""
        return (
            self._owns_server
            and self._process is not None
            and self._process.poll() is None
        )

    @property
    def start_count(self) -> int:
        """Number of times a new server process was launched."""
        return self._start_count

    def is_server_reachable(self, timeout: float = 0.5) -> bool:
        """Return True when a TCP connection to the SDK port succeeds."""
        try:
            with socket.create_connection((self.host, self.port), timeout=timeout):
                return True
        except (OSError, ValueError):
            return False

    def ensure_running(self) -> OpenRGBServerStatus:
        """Ensure a server is listening, starting Jarvis's own if needed.

        Returns quickly with ``ready=False`` after one bounded attempt when the
        server cannot be started or reached. No retry loop is started here.
        """
        with self._lock:
            if self._owns_server and self._process is not None:
                if self._process.poll() is None:
                    if self.is_server_reachable(0.5):
                        return self._success("managed")
                    # Our process is alive but the port is not open yet. Give
                    # it the same bounded wait instead of starting a second one.
                    deadline = time.monotonic() + self.timeout
                    while time.monotonic() < deadline:
                        if self._process.poll() is not None:
                            self._owns_server = False
                            self._process = None
                            message = "OpenRGB server exited during startup"
                            print(f"[OPENRGB] {message}.", flush=True)
                            return OpenRGBServerStatus(
                                False, "failed", message, None, self._log_path,
                            )
                        if self.is_server_reachable(0.5):
                            return self._success("managed")
                        time.sleep(self.poll_interval)
                    print(
                        f"[OPENRGB] Timed out after {self.timeout:g}s waiting for "
                        f"TCP {self.host}:{self.port}; stopping managed server.",
                        flush=True,
                    )
                    self._stop_own_process()
                    return OpenRGBServerStatus(
                        False, "timeout",
                        f"timed out after {self.timeout:g}s waiting for TCP "
                        f"{self.host}:{self.port}",
                        None, self._log_path,
                    )

                # A stale process handle from an earlier failed start.
                self._process = None
                self._owns_server = False

            if self.is_server_reachable(0.5):
                # Already running before Jarvis touched it. Never stop it.
                self._owns_server = False
                self._process = None
                self._last_mode = "external"
                message = (
                    f"OpenRGB server already listening on {self.host}:{self.port}; "
                    "using existing external server (not managed by Jarvis)."
                )
                print(f"[OPENRGB] {message}", flush=True)
                self._last_status = OpenRGBServerStatus(
                    True, "external", message, None, self._log_path,
                )
                return self._last_status

            self._start_count += 1
            print(
                f"[OPENRGB] Starting OpenRGB server: {' '.join(self._command)}",
                flush=True,
            )
            self._open_log()
            popen_kwargs = {
                "stdout": self._log_handle if self._log_handle is not None
                else subprocess.DEVNULL,
                "stderr": subprocess.STDOUT,
                "close_fds": True,
            }
            if os.name == "posix":
                popen_kwargs["start_new_session"] = True
            try:
                self._process = subprocess.Popen(self._command, **popen_kwargs)
            except OSError as exc:
                self._owns_server = False
                self._process = None
                message = f"could not start OpenRGB server: {exc}"
                print(f"[OPENRGB] {message}", flush=True)
                if self._log_handle is not None:
                    print(
                        f"[OPENRGB] See server log: {self._log_path}",
                        flush=True,
                    )
                status = OpenRGBServerStatus(
                    False, "failed", message, None, self._log_path,
                )
                self._last_status = status
                return status

            self._owns_server = True
            print(
                f"[OPENRGB] Waiting for TCP {self.host}:{self.port} "
                f"(timeout {self.timeout:g}s)...",
                flush=True,
            )
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline:
                if self._process.poll() is not None:
                    code = self._process.returncode
                    self._owns_server = False
                    self._process = None
                    message = (
                        f"OpenRGB server exited during startup with code {code}; "
                        f"see {self._log_path}"
                    )
                    print(f"[OPENRGB] {message}.", flush=True)
                    status = OpenRGBServerStatus(
                        False, "failed", message, None, self._log_path,
                    )
                    self._last_status = status
                    return status
                if self.is_server_reachable(0.5):
                    pid = self._process.pid
                    message = (
                        f"Server is ready (pid {pid}, TCP {self.host}:{self.port})."
                    )
                    print(f"[OPENRGB] {message}", flush=True)
                    status = OpenRGBServerStatus(
                        True, "managed", message, pid, self._log_path,
                    )
                    self._last_status = status
                    return status
                time.sleep(self.poll_interval)

            print(
                f"[OPENRGB] Timed out after {self.timeout:g}s waiting for "
                f"TCP {self.host}:{self.port}; stopping managed server.",
                flush=True,
            )
            self._stop_own_process()
            message = (
                f"timed out after {self.timeout:g}s waiting for TCP "
                f"{self.host}:{self.port}"
            )
            status = OpenRGBServerStatus(
                False, "timeout", message, None, self._log_path,
            )
            self._last_status = status
            return status

    def stop(self) -> bool:
        """Stop only a server this manager started. Returns True if stopped."""
        with self._lock:
            if not self._owns_server or self._process is None:
                if self._last_mode == "external":
                    print(
                        "[OPENRGB] Not stopping external OpenRGB server "
                        "(not managed by Jarvis).",
                        flush=True,
                    )
                else:
                    print(
                        "[OPENRGB] No managed OpenRGB server is running.",
                        flush=True,
                    )
                return False
            pid = self._process.pid
            print(f"[OPENRGB] Stopping managed OpenRGB server (pid {pid}).", flush=True)
            self._stop_own_process()
            return True

    def status_payload(self) -> dict:
        """Return a small status snapshot for logs/IPC."""
        return {
            "mode": self._last_mode,
            "ready": bool(self._last_status and self._last_status.ready),
            "managed_by_jarvis": self.owns_server,
            "pid": self._process.pid if self._process is not None
            and self._process.poll() is None else None,
            "start_count": self._start_count,
            "log_path": str(self._log_path),
        }

    def _success(self, mode: str) -> OpenRGBServerStatus:
        pid = self._process.pid if self._process is not None else None
        message = (
            f"Server is ready (pid {pid}, TCP {self.host}:{self.port})."
            if mode == "managed"
            else f"Using existing external server on {self.host}:{self.port}."
        )
        status = OpenRGBServerStatus(
            True, mode, message, pid, self._log_path,
        )
        self._last_status = status
        return status

    def _open_log(self) -> None:
        if self._log_handle is not None:
            return
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = open(self._log_path, "ab", buffering=0)
        except OSError:
            # The server still runs; only its output is discarded.
            self._log_handle = None

    def _close_log(self) -> None:
        if self._log_handle is None:
            return
        try:
            self._log_handle.close()
        except OSError:
            pass
        finally:
            self._log_handle = None

    def _stop_own_process(self) -> None:
        process = self._process
        self._owns_server = False
        if process is None:
            self._close_log()
            return

        def signal_tree(sig: signal.Signals) -> None:
            # The server is started in its own session/process group so the
            # whole Flatpak/bwrap/openrgb tree can be stopped, not just the
            # flatpak driver process.
            if os.name == "posix":
                try:
                    os.killpg(os.getpgid(process.pid), sig)
                    return
                except (ProcessLookupError, OSError):
                    pass
            try:
                if sig == signal.SIGTERM:
                    process.terminate()
                else:
                    process.kill()
            except OSError:
                pass

        signal_tree(signal.SIGTERM)
        try:
            process.wait(timeout=self.stop_timeout)
        except subprocess.TimeoutExpired:
            print(
                f"[OPENRGB] Managed server pid {process.pid} did not stop after "
                f"{self.stop_timeout:g}s; forcing kill.",
                flush=True,
            )
            signal_tree(signal.SIGKILL)
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
        except OSError:
            pass
        self._process = None
        self._close_log()