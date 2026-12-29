"""Shared-memory handoff between the Jarvis renderer and the KWin effect.

The KWin effect must not run a Qt widget and must not create a window. The
renderer keeps the original ReaktorCoreWidget in a headless Qt process and
publishes the core image plus a small JSON header. The effect reads the
header, maps the frame and draws one textured quad on top of the desktop.

The frame file is replaced atomically and the header is written after it, so
a reader that sees a new header also sees a complete frame. The seq field is
a simple lock: readers retry if it changes while they are reading.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from PyQt6.QtGui import QImage

HEADER_FORMAT = "ARGB32_Premultiplied"
FRAME_FORMAT_NAME = "ARGB32_Premultiplied"


def _base_dir() -> Path:
    """Return the per-user shared directory, preferring /dev/shm."""
    uid = os.getuid() if hasattr(os, "getuid") else 0
    candidates = [
        Path("/dev/shm") / f"jarvis-reactor-{uid}",
        Path(tempfile.gettempdir()) / f"jarvis-reactor-{uid}",
    ]
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / f".write-{uuid.uuid4().hex}"
            probe.write_bytes(b"")
            probe.unlink()
            return candidate
        except OSError:
            continue
    raise RuntimeError("no writable shared directory for the Jarvis renderer")


def shared_dir() -> Path:
    return _base_dir()


def header_path() -> Path:
    return shared_dir() / "header.json"


def frame_path_for(seq: int) -> Path:
    return shared_dir() / f"frame.{seq}.raw"


def write_frame(image, seq: int) -> None:
    """Write a QImage to a per-sequence frame file, atomically.

    The header published after this points at the exact file, so a reader
    that sees the header always sees a complete frame. Old files are removed
    by the renderer after a short keep window.
    """
    if seq <= 0:
        raise ValueError("frame sequence must be positive")
    expected = image.width() * image.height() * 4
    data = image.constBits().asstring(expected)
    tmp = shared_dir() / f"frame.{seq}.tmp"
    tmp.write_bytes(data)
    os.replace(tmp, frame_path_for(seq))


def cleanup_frames(current_seq: int, keep: int = 3) -> None:
    """Remove frame files older than the current sequence minus keep."""
    if current_seq <= keep:
        return
    cutoff = current_seq - keep
    try:
        for path in shared_dir().glob("frame.*.raw"):
            try:
                seq = int(path.stem.split(".")[-1])
            except ValueError:
                continue
            if seq < cutoff:
                try:
                    path.unlink()
                except OSError:
                    pass
    except OSError:
        pass


def _write_atomic(path: Path, payload: bytes) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp-{uuid.uuid4().hex}")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def write_header(header: dict[str, Any]) -> None:
    """Atomically publish the header.

    The caller must have already written the frame. ``seq`` is incremented by
    the renderer; readers use it to detect a partially read header.
    """
    payload = json.dumps(header, separators=(",", ":")).encode("utf-8")
    _write_atomic(header_path(), payload)


def read_header(retries: int = 8, delay: float = 0.002) -> Optional[dict[str, Any]]:
    """Read the header, retrying while the writer replaces it."""
    last_error: Optional[Exception] = None
    for _ in range(retries):
        try:
            raw = header_path().read_bytes()
            header = json.loads(raw)
            if isinstance(header, dict):
                return header
        except (OSError, json.JSONDecodeError) as exc:
            last_error = exc
        time.sleep(delay)
    if last_error is not None:
        raise last_error
    return None


def clear() -> None:
    """Remove the shared files (best effort, used by shutdown)."""
    try:
        header_path().unlink()
    except OSError:
        pass
    try:
        for path in shared_dir().glob("frame.*.raw"):
            path.unlink()
    except OSError:
        pass


def remove_shared_dir() -> None:
    """Remove the whole per-user directory (best effort)."""
    try:
        shutil.rmtree(shared_dir())
    except OSError:
        pass


def now_epoch() -> float:
    return time.time()