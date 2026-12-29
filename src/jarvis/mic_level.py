"""Cross-process microphone level for the dashboard energy core.

The daemon captures audio separately from the Qt dashboard. This module shares a
small, atomically replaced level file so the AI core can react to the actual
microphone signal instead of a synthetic oscillation. The value is normalized
to 0..1 by the capturer; this module only validates and timestamps it.
"""
from __future__ import annotations

import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

_DEFAULT_MIC_LEVEL_PATH = Path(tempfile.gettempdir()) / "jarvis_mic_level"
MIC_LEVEL_PATH = Path(os.environ.get("JARVIS_MIC_LEVEL_PATH") or _DEFAULT_MIC_LEVEL_PATH)
_INTERVAL_S = 0.1
_REFERENCE_RMS = 0.05

_level_lock = threading.Lock()
_level = 0.0
_writer: Optional[threading.Thread] = None
_stop = threading.Event()


def _path() -> Path:
    return MIC_LEVEL_PATH


def normalize_mic_level(rms: float) -> float:
    """Normalize an RMS value to the 0..1 range published to the core."""
    try:
        value = max(0.0, min(1.0, float(rms) / _REFERENCE_RMS))
    except (TypeError, ValueError):
        value = 0.0
    return value


def _write(path: Path, level: float) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(f"{level:.6f}\n", encoding="utf-8")
    os.replace(tmp, path)


def _writer_loop() -> None:
    while not _stop.wait(_INTERVAL_S):
        with _level_lock:
            value = _level
        try:
            _write(_path(), value)
        except OSError:
            pass


def _ensure_writer() -> None:
    global _writer
    with _level_lock:
        if _writer is not None and _writer.is_alive():
            return
        _stop.clear()
        _writer = threading.Thread(target=_writer_loop, name="jarvis-mic-level", daemon=True)
        _writer.start()


def update_mic_level(level: float) -> None:
    """Store a normalized 0..1 level; the writer flushes it periodically."""
    try:
        value = max(0.0, min(1.0, float(level)))
    except (TypeError, ValueError):
        value = 0.0
    global _level
    with _level_lock:
        _level = value
    _ensure_writer()


def reset_mic_level() -> None:
    update_mic_level(0.0)


def read_mic_level(max_age_s: float = 0.75, path: Optional[Path] = None) -> Optional[float]:
    """Return a fresh level, or None when the file is missing/stale/unreadable."""
    target = Path(path) if path is not None else _path()
    try:
        if time.time() - target.stat().st_mtime > max_age_s:
            return None
        value = float(target.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    return max(0.0, min(1.0, value))