"""Real desktop output metadata handoff (Phase 72).

The renderer runs with QT_QPA_PLATFORM=offscreen, so its Qt screen is the
virtual offscreen screen (often 800x800). The native KWin effect, however,
draws on a real compositor output (for example HDMI-A-2, 1920x1080). The
effect enforces output name and pixel-dimension matching to avoid drawing on
the wrong monitor. This module turns the real desktop output geometry into the
pixel-space header values both sides agree on.

No Qt widgets or windows are involved. The main desktop process supplies the
real output; the offscreen renderer never publishes its virtual Qt screen as
real desktop geometry.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class OutputMetadata:
    """Target KWin output in physical pixel coordinates.

    ``name`` is the KWin output name (e.g. ``HDMI-A-2``). ``pixel_width`` and
    ``pixel_height`` are the output's pixel size at the current scale. ``dpr``
    is the scale used to convert logical pixels to physical pixels.
    """

    name: str
    pixel_width: int
    pixel_height: int
    dpr: float = 1.0
    logical_width: int = 0
    logical_height: int = 0

    def as_header(self) -> dict[str, Any]:
        return {
            "screen": self.name,
            "screen_width": int(self.pixel_width),
            "screen_height": int(self.pixel_height),
            "logical_width": int(self.logical_width or round(self.pixel_width / max(1.0, self.dpr))),
            "logical_height": int(self.logical_height or round(self.pixel_height / max(1.0, self.dpr))),
            "dpr": float(self.dpr or 1.0),
        }


def metadata_from_mapping(data: dict[str, Any]) -> Optional[OutputMetadata]:
    """Parse output metadata from an IPC/header mapping.

    Returns None when the mapping does not describe a usable concrete output.
    An empty/None screen name is rejected: it is the offscreen virtual screen,
    not a loadable KWin output.
    """
    if not isinstance(data, dict):
        return None
    name = data.get("screen")
    if not isinstance(name, str) or not name.strip():
        return None
    try:
        pixel_width = int(data.get("screen_width") or 0)
        pixel_height = int(data.get("screen_height") or 0)
        dpr = float(data.get("dpr") or 1.0)
    except (TypeError, ValueError):
        return None
    if pixel_width <= 0 or pixel_height <= 0 or dpr <= 0:
        return None
    logical_width = int(data.get("logical_width") or 0)
    logical_height = int(data.get("logical_height") or 0)
    return OutputMetadata(
        name=name,
        pixel_width=pixel_width,
        pixel_height=pixel_height,
        dpr=dpr,
        logical_width=logical_width or round(pixel_width / dpr),
        logical_height=logical_height or round(pixel_height / dpr),
    )


def output_metadata_for_screen(screen) -> Optional[OutputMetadata]:
    """Build OutputMetadata from an X11/Wayland QScreen in the main process.

    The main desktop process normally uses the real compositor platform
    (wayland or xcb), so ``QScreen.geometry()`` and ``devicePixelRatio()``
    describe the real output. ``screen.name()`` is the KWin output name on
    Wayland and the RandR name on X11.
    """
    if screen is None:
        return None
    try:
        name = str(screen.name() or "").strip()
        if not name:
            return None
        full = screen.geometry()
        dpr = float(screen.devicePixelRatio() or 1.0)
        if dpr <= 0:
            dpr = 1.0
        pixel_width = int(round(full.width() * dpr))
        pixel_height = int(round(full.height() * dpr))
        if pixel_width <= 0 or pixel_height <= 0:
            return None
        return OutputMetadata(
            name=name,
            pixel_width=pixel_width,
            pixel_height=pixel_height,
            dpr=dpr,
            logical_width=full.width(),
            logical_height=full.height(),
        )
    except Exception:
        return None


def _read_qt_screen(screen) -> Optional[OutputMetadata]:
    """Read the real screen geometry when the current process is not offscreen.

    This is only used in the main desktop process. If that process itself runs
    on the offscreen Qt platform (tests/headless), Qt's screen is virtual and
    must not be published as desktop geometry; return None instead.
    """
    try:
        from PyQt6.QtGui import QGuiApplication

        if QGuiApplication.platformName() == "offscreen":
            return None
    except Exception:
        return None
    return output_metadata_for_screen(screen)


def resolve_output_metadata(
    requested_screen: Optional[str] = None,
    *,
    screen_lookup=None,
    current_screen=None,
) -> Optional[OutputMetadata]:
    """Resolve real output metadata for the main process.

    ``screen_lookup(name)`` and ``current_screen()`` are injectable for tests.
    Falls back to the current/primary screen only when the main process is on a
    real Qt platform. The offscreen platform never produces metadata.
    """
    try:
        from PyQt6.QtGui import QGuiApplication

        if QGuiApplication.platformName() == "offscreen":
            return None
    except Exception:
        return None

    screen = None
    if requested_screen and screen_lookup is not None:
        screen = screen_lookup(requested_screen)
    if screen is None and current_screen is not None:
        screen = current_screen()
    if screen is None:
        try:
            from PyQt6.QtGui import QGuiApplication

            screens = QGuiApplication.screens()
            if requested_screen:
                for candidate in screens:
                    if candidate.name() == requested_screen:
                        screen = candidate
                        break
            if screen is None:
                screen = QGuiApplication.primaryScreen()
        except Exception:
            return None
    return output_metadata_for_screen(screen)


def is_offscreen_platform(platform_name: Optional[str] = None) -> bool:
    """Return True for the headless virtual Qt screen platform."""
    name = platform_name
    if name is None:
        try:
            from PyQt6.QtGui import QGuiApplication

            name = QGuiApplication.platformName()
        except Exception:
            name = os.environ.get("QT_QPA_PLATFORM", "")
    return str(name or "").strip().lower() == "offscreen"
