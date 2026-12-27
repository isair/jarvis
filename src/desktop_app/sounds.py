"""Local sound playback for Jarvis UI cues."""

from __future__ import annotations

import os
from typing import Optional

from PyQt6.QtCore import QUrl

_ASSET_DIR = os.path.join(os.path.dirname(__file__), "desktop_assets")


def sound_path(name: str) -> str:
    return os.path.join(_ASSET_DIR, f"{name}.wav")


class SoundPlayer:
    """Plays short local WAV cues without any external service."""

    def __init__(self) -> None:
        self._effect = None
        self._available = False
        try:
            from PyQt6.QtMultimedia import QSoundEffect  # type: ignore
            self._QSoundEffect = QSoundEffect
            self._available = True
        except Exception:
            self._QSoundEffect = None
            self._available = False

    def play(self, name: str) -> None:
        if not self._available:
            return
        path = sound_path(name)
        if not os.path.exists(path):
            return
        try:
            if self._effect is None:
                self._effect = self._QSoundEffect()
            self._effect.setSource(QUrl.fromLocalFile(path))
            self._effect.setVolume(0.6)
            self._effect.play()
        except Exception:
            pass

