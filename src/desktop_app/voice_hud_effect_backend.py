"""KWin effect backend for the Jarvis voice HUD.

The overlay is normally a separate Qt process with a LayerShellQt window.
For the native Plasma integration that process is instead a headless renderer:
it owns the original ReaktorCoreWidget, publishes the reactor image through
shared memory, and the installed KWin effect draws it in the compositor. No
window, input region or focusable surface is created, so click-through and
focus behaviour are inherent rather than configured.

The controller (voice_hud_controller.py) only needs the small overlay
interface used by the LayerShell backend: configure, set_state, shutdown,
last_error and is_alive.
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
from typing import Any, Optional

from desktop_app import voice_hud_shared
from desktop_app import voice_hud_output


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _log(message: str) -> None:
    try:
        from jarvis.debug import debug_log

        debug_log(message, "voice_hud")
    except Exception:
        pass


def _stderr_warn(message: str) -> None:
    if os.environ.get("JARVIS_VOICE_DEBUG") == "1":
        try:
            sys.stderr.write(message + "\n")
            sys.stderr.flush()
        except Exception:
            pass


class KWinEffectOverlay:
    """Overlay adapter used by VoiceHUDController for the KWin effect."""

    def __init__(self, size_percent: int = 65, startup_timeout: float = 8.0,
                 display_mode: str = "always_large", small_position: str = "bottom_right"):
        self._status_file = None
        self._size_percent = max(1, min(100, int(size_percent)))
        self._display_mode = str(display_mode or "always_large")
        self._small_position = str(small_position or "bottom_right")
        self._startup_timeout = float(startup_timeout)
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._ready = threading.Event()
        self._responses: queue.Queue = queue.Queue()
        self._screen: Optional[str] = None
        self._output_metadata: Optional[voice_hud_output.OutputMetadata] = None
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
        now = time.monotonic()
        self._start_failures += 1
        if now - self._last_failure_logged >= 5.0:
            self._last_failure_logged = now
            _log(f"renderer not ready: {reason} (attempt {self._start_failures})")
            _stderr_warn("voice-hud: " + reason)

    def _env(self) -> dict[str, str]:
        env = os.environ.copy()
        src = str(Path(__file__).resolve().parents[1])  # .../src
        old = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = src + (os.pathsep + old if old else "")
        # The renderer is deliberately headless; it must never create a window.
        env["QT_QPA_PLATFORM"] = "offscreen"
        env.setdefault("JARVIS_VOICE_DEBUG", "0")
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
            "desktop_app.voice_hud_renderer",
            "--size-percent",
            str(self._size_percent),
            "--display-mode",
            self._display_mode,
            "--small-position",
            self._small_position,
        ]
        if self._screen:
            cmd.extend(["--screen", self._screen])
        if self._output_metadata is not None:
            meta = self._output_metadata
            cmd.extend([
                "--output-name", meta.name,
                "--output-width", str(meta.pixel_width),
                "--output-height", str(meta.pixel_height),
                "--output-dpr", str(meta.dpr),
                "--output-logical-width", str(meta.logical_width),
                "--output-logical-height", str(meta.logical_height),
            ])
        if self._theme:
            cmd.extend(["--theme", self._theme])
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
            self._last_error = f"could not start renderer: {exc}"
            self._proc = None
            return False
        self._ready.clear()
        self._last_error = ""
        _log(f"renderer process started pid={self._proc.pid} cmd={' '.join(cmd[1:])}")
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
                    _log(f"renderer ready pid={proc.pid} screen={msg.get('screen')!r} "
                         f"theme={msg.get('theme')!r} core={msg.get('core_size')}")
                    self._ready.set()
                else:
                    self._responses.put(msg)
        except Exception:
            pass
        if proc is self._proc:
            self._ready.clear()
            if self._proc is not None and self._proc.poll() is not None:
                self._last_error = self._last_error or "renderer exited"

    def _read_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                text = line.rstrip()
                if not text:
                    continue
                if proc is not self._proc:
                    return
                self._last_error = text
                _log(f"renderer stderr: {text}")
        except Exception:
            pass

    def _wait_ready(self, timeout: float = 3.0) -> bool:
        return self._ready.wait(timeout)

    def _send(self, payload: dict[str, Any], wait: bool = True,
              timeout: float = 3.0) -> bool:
        with self._write_lock:
            if self._proc is None or self._proc.poll() is not None or self._proc.stdin is None:
                self._last_error = self._last_error or "renderer is not running"
                return False
            payload = dict(payload)
            payload["id"] = uuid.uuid4().hex
            try:
                self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
                self._proc.stdin.flush()
            except Exception as exc:
                self._last_error = f"renderer write failed: {exc}"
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
            # A stale response (should not happen with ids): keep it aside.
            self._responses.put(msg)
        self._last_error = self._last_error or "renderer response timed out"
        return False

    def configure(self, screen: Optional[str] = None, theme: Optional[str] = None,
                  size_percent: Optional[int] = None,
                  output_metadata: Optional[voice_hud_output.OutputMetadata] = None,
                  display_mode: Optional[str] = None,
                  small_position: Optional[str] = None,
                  small_size_percent: Optional[int] = None) -> bool:
        with self._lock:
            if screen is not None:
                self._screen = screen
            if output_metadata is not None:
                self._output_metadata = output_metadata
                self._screen = output_metadata.name
            if theme is not None:
                self._theme = theme
            if size_percent is not None:
                self._size_percent = max(1, min(100, int(size_percent)))
            if display_mode is not None:
                self._display_mode = str(display_mode)
            if small_position is not None:
                self._small_position = str(small_position)
            if not self._launch_locked():
                self._last_error = self._last_error or "renderer did not become ready"
                self._note_start_failure(self._last_error)
                return False
        if not self._wait_ready(timeout=3.0):
            self._last_error = self._last_error or "renderer did not become ready"
            self._note_start_failure(self._last_error)
            return False
        payload = {
            "cmd": "configure",
            "screen": self._screen,
            "theme": self._theme,
            "size_percent": self._size_percent,
            "display_mode": self._display_mode,
            "small_position": self._small_position,
        }
        if self._output_metadata is not None:
            payload.update(self._output_metadata.as_header())
        ok = self._send(payload, wait=True, timeout=5.0)
        if not ok:
            self._note_start_failure(self._last_error or "renderer configure failed")
            return False
        # Wait for the renderer to publish its first hidden header so the
        # effect cannot show a stale frame from a previous run.
        deadline = time.monotonic() + 2.0
        pid = self.pid
        while time.monotonic() < deadline:
            try:
                header = voice_hud_shared.read_header(retries=1, delay=0.01)
            except Exception:
                header = None
            if header and header.get("pid") == pid and int(header.get("visible", 0)) == 0:
                return True
            time.sleep(0.02)
        self._last_error = "renderer did not publish a clean hidden header"
        return False

    def set_state(self, state: str) -> bool:
        state = str(state).upper()
        with self._lock:
            if not self.ready:
                if not self._launch_locked():
                    self._note_start_failure(self._last_error or "renderer failed to start")
                    return False
        if not self._ready.wait(timeout=3.0):
            self._last_error = self._last_error or "renderer did not become ready"
            self._note_start_failure(self._last_error)
            return False
        ok = self._send({"cmd": "state", "state": state}, wait=False)
        _log(f"renderer state sent: {state} ok={ok}")
        return ok

    def shutdown(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._ready.clear()
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.write(json.dumps({"cmd": "shutdown", "id": uuid.uuid4().hex}) + "\n")
                proc.stdin.flush()
        except Exception:
            pass
        try:
            proc.wait(timeout=3.0)
        except Exception:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except Exception:
                proc.kill()
        voice_hud_shared.remove_shared_dir()
        _log("renderer stopped")

def _kwin_plugin_roots() -> list[Path]:
    """Return Qt plugin roots that KWin's plugin loader searches.

    KWin uses KPluginMetaData::findPlugins("kwin/effects/plugins"), which scans
    QCoreApplication::pluginPaths(). The system Qt plugin directories are
    always present; QT_PLUGIN_PATH adds user-local roots. A user plugin path
    that is not in QT_PLUGIN_PATH will not be loaded by KWin.
    """
    roots = {
        Path("/usr/lib/qt6/plugins"),
        Path("/usr/lib/x86_64-linux-gnu/qt6/plugins"),
        Path("/usr/local/lib/qt6/plugins"),
    }
    for entry in os.environ.get("QT_PLUGIN_PATH", "").split(os.pathsep):
        if entry:
            roots.add(Path(entry))
    return list(roots)


def _kwin_effect_installed() -> bool:
    plugin = Path("jarvis-reactor.so")
    for root in _kwin_plugin_roots():
        if (root / "kwin" / "effects" / "plugins" / plugin).is_file():
            return True
    return False


def kwin_effect_installed_and_enabled() -> bool:
    """Return True when the Jarvis native KWin effect is installed and enabled.

    install.sh installs the Qt/KPluginFactory plugin into
    <qt plugin dir>/kwin/effects/plugins and enables the
    "jarvis-reactorEnabled" key in ~/.config/kwinrc. The old KPackage at
    ~/.local/share/kwin/effects/jarvis-reactor is not used and is intentionally
    not accepted here: a KPackage without X-Plasma-API is the script/declarative
    path and cannot load this native C++ plugin.
    """
    if not _kwin_effect_installed():
        return False
    kwinrc = Path(os.environ.get("KWINRC", Path.home() / ".config" / "kwinrc"))
    try:
        import configparser

        cfg = configparser.RawConfigParser()
        cfg.read(kwinrc)
        # KWin 6.8 reads "<plugin-id>Enabled" from the [Plugins] group.
        return cfg.getboolean("Plugins", "jarvis-reactorEnabled", fallback=False)
    except Exception:
        return False


def build_voice_hud_overlay(size_percent: int = 65, display_mode: str = "always_large",
                            small_position: str = "bottom_right"):
    backend = os.environ.get("JARVIS_VOICE_HUD_BACKEND", "auto").strip().lower()
    if backend in ("", "auto"):
        use_kwin = (
            os.environ.get("XDG_SESSION_TYPE") == "wayland"
            and "KDE" in os.environ.get("XDG_CURRENT_DESKTOP", "").upper()
            and kwin_effect_installed_and_enabled()
        )
    else:
        use_kwin = backend == "kwin"

    if use_kwin:
        return KWinEffectOverlay(size_percent=size_percent, display_mode=display_mode,
                                 small_position=small_position)

    if backend == "kwin":
        _log("JARVIS_VOICE_HUD_BACKEND=kwin but the effect is not installed/enabled; "
             "using the LayerShell overlay instead")
        _stderr_warn("voice-hud: KWin effect not installed/enabled; using LayerShell")
    from desktop_app import voice_hud_ipc

    return voice_hud_ipc.IPCOverlay(size_percent=size_percent)
