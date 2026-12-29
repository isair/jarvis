"""Native LayerShellQt helper loading for the Wayland HUD.

PyQt6 has no LayerShellQt binding, and LayerShellQt only configures a QWindow.
The overlay process therefore loads a tiny C++ shared library that receives
the QWindow/QScreen pointers (via PyQt6.sip) and applies the layer-shell
properties. The library is built from ``tools/layershell_helper``; if it is
missing on Wayland, the overlay refuses to show an ordinary window and exits
with an error instead of silently falling back.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional


# LayerShellQt::Window::Layer
_LAYER_OVERLAY = 3
# AnchorTop | AnchorBottom | AnchorLeft | AnchorRight
_ANCHORS_ALL = 0xF
# KeyboardInteractivityNone
_KEYBOARD_NONE = 0


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _library_candidates() -> list[Path]:
    root = _repo_root()
    candidates: list[Path] = []
    env = os.environ.get("JARVIS_LAYERSHELL_LIB")
    if env:
        candidates.append(Path(env))
    candidates.extend([
        root / "build" / "layershell_helper" / "libjarvis_layershell.so",
        root / "build" / "layershell_helper" / "libjarvis_layershell.dll",
        root / "src" / "desktop_app" / "layershell_helper" / "libjarvis_layershell.so",
        Path("/usr/local/lib/libjarvis_layershell.so"),
        Path("/usr/lib/libjarvis_layershell.so"),
    ])
    return candidates


def load_helper():
    """Load the native LayerShellQt helper, or return None."""
    for path in _library_candidates():
        try:
            if path.is_file() and os.access(path, os.R_OK):
                return ctypes.CDLL(str(path))
        except OSError:
            continue
    return None


def helper_available() -> bool:
    return load_helper() is not None


def _input_candidates() -> list[Path]:
    root = _repo_root()
    candidates: list[Path] = []
    env = os.environ.get("JARVIS_LAYERSHELL_INPUT_LIB")
    if env:
        candidates.append(Path(env))
    candidates.extend([
        root / "build" / "layershell_helper" / "input" / "libjarvis_layershell.so",
        root / "src" / "desktop_app" / "layershell_helper" / "input" / "libjarvis_layershell.so",
        Path("/usr/local/lib/libjarvis_layershell_input.so"),
        Path("/usr/lib/libjarvis_layershell_input.so"),
    ])
    return candidates


def load_input_helper():
    """Load the native helper that can set an empty Wayland input region."""
    for path in _input_candidates():
        try:
            if path.is_file() and os.access(path, os.R_OK):
                return ctypes.CDLL(str(path))
        except OSError:
            continue
    return None


def set_input_region_empty(qwindow) -> bool:
    """Ask the native Wayland surface to ignore all pointer input.

    LayerShellQt exposes no input-region API, so this calls a small native
    entry point in the helper that obtains the Wayland surface and calls
    wl_surface_set_input_region with an empty region. Returns True on X11
    (Qt's WindowTransparentForInput handles it) or when the native helper
    succeeded.
    """
    try:
        from PyQt6 import sip

        if qwindow is None:
            return True
        ptr = sip.unwrapinstance(qwindow)
    except Exception:
        return False
    lib = load_input_helper()
    if lib is None:
        return False
    fn = getattr(lib, "jarvis_layer_shell_set_input_region_empty", None)
    if fn is None:
        # Older helper without the input-region entry point: fall back to the
        # Qt input-transparent flag (already set on the overlay).
        return False
    try:
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = ctypes.c_int
        rc = fn(ptr)
        return rc == 0
    except Exception:
        return False


def helper_search_paths() -> list[str]:
    return [str(p) for p in _library_candidates()]


def apply_layer_shell(hud, platform: Optional[str] = None) -> bool:
    """Apply layer-shell settings to the HUD's QWindow.

    Returns True on X11 (nothing to do) or when the native helper accepted
    the configuration and the Wayland shell integration is attached. On
    Wayland, False means the caller must not keep an ordinary window visible.
    """
    if platform is None:
        try:
            from PyQt6.QtGui import QGuiApplication

            platform = QGuiApplication.platformName().lower()
        except Exception:
            platform = ""
    if "wayland" not in platform:
        return True

    lib = load_helper()
    if lib is None:
        return False
    configure = getattr(lib, "jarvis_layer_shell_configure", None)
    if configure is None:
        return False

    try:
        from PyQt6 import sip
    except Exception:
        return False

    qwindow = hud.windowHandle()
    if qwindow is None:
        return False
    qscreen = getattr(hud, "screen", None)
    try:
        qwindow_ptr = sip.unwrapinstance(qwindow)
        qscreen_ptr = sip.unwrapinstance(qscreen) if qscreen is not None else None
    except Exception:
        return False

    configure.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    configure.restype = ctypes.c_int
    rc = configure(
        qwindow_ptr,
        qscreen_ptr,
        _LAYER_OVERLAY,
        _ANCHORS_ALL,
        _KEYBOARD_NONE,
        0,       # exclusive zone
        0,       # do not activate on show
    )
    return rc == 0