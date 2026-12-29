"""Local sound playback for Jarvis UI cues.

Qt's QSoundEffect is used when Qt Multimedia is available. On minimal Arch
kernels Qt Multimedia may fail to load (missing GStreamer/security packages);
in that case a local desktop player (paplay/pw-play/aplay/ffplay) is used.
Both paths use files bundled in the repo and never a network service.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from typing import Optional

from PyQt6.QtCore import QUrl

_ASSET_DIR = os.path.join(os.path.dirname(__file__), "desktop_assets")


def sound_path(name: str) -> str:
    return os.path.join(_ASSET_DIR, f"{name}.wav")


class SoundPlayer:
    """Plays short local WAV cues, keeping effects/processes alive."""

    def __init__(self) -> None:
        self._effects: dict[str, object] = {}
        self._qsound = None
        self._qt_multimedia_ok = False
        self._processes: list[subprocess.Popen] = []
        self._last_error: Optional[str] = None
        try:
            from PyQt6.QtMultimedia import QSoundEffect  # type: ignore
            self._qsound = QSoundEffect
            self._qt_multimedia_ok = True
        except Exception as exc:
            self._last_error = f"QtMultimedia unavailable: {exc}"

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def _play_qt(self, name: str, path: str) -> bool:
        if self._qsound is None:
            return False
        try:
            effect = self._effects.get(name)
            if effect is None:
                effect = self._qsound()
                self._effects[name] = effect  # keep a strong reference
            effect.setSource(QUrl.fromLocalFile(path))
            effect.setVolume(0.8)
            ok = effect.play()
            # QSoundEffect.play() returns bool in Qt 6; if unavailable, a
            # non-zero status still indicates a pending playback.
            status = getattr(effect, "status", lambda: None)()
            if ok is False and status not in (None, 2):  # 2 = Ready
                self._last_error = f"QSoundEffect could not play {name} (status={status})"
                return False
            return True
        except Exception as exc:
            self._last_error = f"QSoundEffect failed for {name}: {exc}"
            return False

    def _play_external(self, name: str, path: str) -> bool:
        players = []
        if shutil.which("paplay"):
            players.append(["paplay", path])
        if shutil.which("pw-play"):
            players.append(["pw-play", path])
        if shutil.which("aplay"):
            players.append(["aplay", "-q", path])
        if shutil.which("ffplay"):
            players.append(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path])
        last = None
        for cmd in players:
            try:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                    start_new_session=True,
                )
                self._processes.append(proc)
                # Reap occasionally so the list cannot grow forever.
                if len(self._processes) > 16:
                    self._processes = [p for p in self._processes if p.poll() is None]
                return True
            except Exception as exc:
                last = exc
        if last is not None:
            self._last_error = f"No local audio player could play {name}: {last}"
        return False

    def play(self, name: str) -> bool:
        """Play a bundled cue. Returns False and sets last_error on failure."""
        self._last_error = None
        path = sound_path(name)
        if not os.path.exists(path):
            self._last_error = f"Sound file not found: {path}"
            return False
        if self._qt_multimedia_ok and self._play_qt(name, path):
            return True
        if self._play_external(name, path):
            return True
        if self._last_error is None:
            self._last_error = "No usable audio backend found"
        return False
