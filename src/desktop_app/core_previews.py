"""Core preview image generation and lookup helpers."""

from __future__ import annotations

import os
from typing import Optional

PREVIEW_DIR = os.path.join(os.path.dirname(__file__), "desktop_assets", "core_previews")


def preview_path(core_name: str) -> str:
    return os.path.join(PREVIEW_DIR, f"{core_name}.png")


def ensure_previews() -> None:
    """Generate preview PNGs for all cores if missing."""
    try:
        from desktop_app.ai_core_widget import CORE_THEMES
    except Exception:
        return
    missing = [name for name in CORE_THEMES if not os.path.exists(preview_path(name))]
    if not missing:
        return
    # Render offscreen
    try:
        from PyQt6.QtWidgets import QApplication
        from PyQt6.QtGui import QPixmap
        app = QApplication.instance() or QApplication([])
        from desktop_app.ai_core_widget import AICoreWidget
        os.makedirs(PREVIEW_DIR, exist_ok=True)
        for name in missing:
            w = AICoreWidget(core_theme=name)
            w.resize(320, 320)
            w.show()
            app.processEvents()
            for _ in range(6):
                app.processEvents()
            pix = QPixmap(w.size())
            w.render(pix)
            pix.save(preview_path(name))
            w.close()
        app.processEvents()
    except Exception:
        pass


def get_preview(core_name: str) -> Optional[str]:
    ensure_previews()
    p = preview_path(core_name)
    return p if os.path.exists(p) else None
