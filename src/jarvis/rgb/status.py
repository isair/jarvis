"""RGB status file helpers shared by the daemon, manager and settings UI."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional


def default_status_path() -> Path:
    """Return the per-user RGB status file path."""
    state = os.environ.get("XDG_STATE_HOME")
    base = Path(state) if state else Path.home() / ".local" / "state"
    return base / "jarvis" / "rgb_status.json"


def write_status(status: dict, path: Optional[Path] = None) -> bool:
    """Atomically write the RGB status JSON. Returns True on success."""
    target = Path(path) if path is not None else default_status_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=target.name + ".", suffix=".tmp", dir=str(target.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(status, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
            Path(temporary).replace(target)
        finally:
            try:
                Path(temporary).unlink()
            except FileNotFoundError:
                pass
        return True
    except OSError:
        return False


def read_status(path: Optional[Path] = None) -> Optional[dict]:
    """Read the RGB status JSON, returning None when unavailable/invalid."""
    target = Path(path) if path is not None else default_status_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def format_status(status: Optional[dict]) -> str:
    """Format a status dict for the settings GUI."""
    if not status:
        return ("OpenRGB: no status available.\n"
                "Is RGB disabled or is the daemon not running?")
    if not status.get("enabled"):
        return "OpenRGB: disabled."
    if not status.get("connected"):
        error = status.get("last_error") or "unknown error"
        return f"OpenRGB: not connected.\nError: {error}"
    devices = status.get("devices") or []
    details = status.get("device_details") or []
    names = ", ".join(str(d.get("name", "?")) for d in details) or ", ".join(devices)
    lines = [
        f"Connected: {len(devices)} device(s): {names}",
        f"State: {status.get('state', '?')} (base: {status.get('base_color', '?')})",
        f"Protocol: v{status.get('protocol_version', '?')} | "
        f"Audio: {status.get('audio_level', 0):.2f}",
    ]
    if status.get("last_error"):
        lines.append(f"Warning: {status['last_error']}")
    return "\n".join(lines)