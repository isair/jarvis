"""Dedicated, large-format Jarvis energy core view.

A focused window that shows the AICoreWidget at a large size with only a
handful of status indicators around it. Mirrors the existing DashboardWindow
styling but keeps the core as the dominant element.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from PyQt6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget, QComboBox,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFont, QPixmap

from desktop_app.reaktor_core_widget import ReaktorCoreWidget
from desktop_app.themes import apply_theme
from jarvis.activity import JarvisState, get_jarvis_state
from jarvis.core_themes import CORE_THEMES, resolve_core_theme, core_hex


class EnergyCoreWindow(QWidget):
    core_preview_requested = pyqtSignal(str)

    def __init__(self, parent=None, theme: str = "dark_amber", accent: str | None = None,
                 core_theme: str | None = None, **kwargs):
        super().__init__(parent)
        self.setWindowTitle("🤖 Jarvis Energy Core")
        self.setMinimumSize(640, 640)
        self.resize(900, 900)
        self._theme = theme
        self._accent = accent
        self._core_theme = core_theme or "classic_amber"
        self._state = JarvisState.IDLE

        self._apply_styles()
        self._build_ui()

        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._poll_audio)
        self._timer.start()

        self._audio_timer = QTimer(self)
        self._audio_timer.setInterval(33)
        self._audio_timer.timeout.connect(self._poll_state)
        self._audio_timer.start()

    def _poll_audio(self):
        """Poll the real TTS engine for its current audio level."""
        try:
            from jarvis import daemon as daemon_module
            engine = getattr(daemon_module, "_global_tts_engine", None)
            if engine is not None and hasattr(engine, "get_audio_level"):
                from desktop_app.reaktor_core_widget import set_ui_audio_level
                set_ui_audio_level(engine.get_audio_level() or 0.0)
            else:
                from desktop_app.reaktor_core_widget import set_ui_audio_level
                set_ui_audio_level(0.0)
        except Exception:
            pass

    def _poll_state(self):
        try:
            st = get_jarvis_state().state
        except Exception:
            return
        self._state = st
        self.core._state = st
        self.state_label.setText(str(getattr(st, "value", st)).upper())
        self.core.update()

    def _apply_styles(self):
        apply_theme(self, self._theme, self._accent)
        self.setStyleSheet(self.styleSheet() + "\n" + _EC_STYLESHEET)

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel("ENERGY CORE")
        title.setObjectName("ecTitle")
        header.addWidget(title)
        header.addStretch()
        self.state_label = QLabel("IDLE")
        self.state_label.setObjectName("ecState")
        header.addWidget(self.state_label)
        root.addLayout(header)

        # Core selector
        selector_row = QHBoxLayout()
        selector_label = QLabel("Core:")
        selector_label.setObjectName("ecInfo")
        selector_row.addWidget(selector_label)
        self.core_selector = QComboBox()
        self.core_selector.setIconSize(QPixmap(32, 32).size())
        try:
            from desktop_app.core_previews import get_preview, ensure_previews
            ensure_previews()
            from PyQt6.QtGui import QIcon
            for key, info in CORE_THEMES.items():
                icon = QIcon()
                p = get_preview(key)
                if p:
                    pix = QPixmap(p)
                    if not pix.isNull():
                        icon = QIcon(pix.scaled(32, 32, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
                self.core_selector.addItem(icon, info["name"], key)
        except Exception:
            for key, info in CORE_THEMES.items():
                self.core_selector.addItem(info["name"], key)
        self.core_selector.setCurrentIndex(
            self.core_selector.findData(resolve_core_theme(self._core_theme))
        )
        self.core_selector.currentIndexChanged.connect(self._on_core_changed)
        selector_row.addWidget(self.core_selector)
        selector_row.addStretch()
        root.addLayout(selector_row)

        self.core = ReaktorCoreWidget(
            theme=self._theme, accent=self._accent, core_theme=self._core_theme,
        )
        root.addWidget(self.core, 1)

        footer = QHBoxLayout()
        footer.setSpacing(16)
        self.cpu_label = QLabel("CPU -")
        self.ram_label = QLabel("RAM -")
        self.lm_label = QLabel("LM: -")
        for lab in (self.cpu_label, self.ram_label, self.lm_label):
            lab.setObjectName("ecInfo")
            footer.addWidget(lab)
        footer.addStretch()
        root.addLayout(footer)

    def _on_core_changed(self, index):
        key = self.core_selector.itemData(index)
        if not key:
            return
        self._core_theme = key
        if hasattr(self.core, "apply_core_theme"):
            self.core.apply_core_theme(key)
        try:
            self.core_preview_requested.emit(key)
        except Exception:
            pass
        # Sync RGB
        try:
            from jarvis.core_themes import core_hex
            color = core_hex(key)
            from jarvis import daemon as daemon_module
            process = None
            try:
                from desktop_app.app import JarvisSystemTray
                # Try to get daemon process from parent
            except Exception:
                pass
            from jarvis.daemon import _global_rgb_manager
            if _global_rgb_manager is not None:
                _global_rgb_manager.set_base_color(color)
        except Exception as e:
            from jarvis.debug import debug_log
            debug_log(f"RGB core color sync failed: {e}", "gui")
        # Save to config
        try:
            from jarvis.config import get_config_path, _load_json, _save_json
            cp = get_config_path()
            cfg = _load_json(cp) or {}
            cfg["core_theme"] = key
            cfg["ui_core_theme"] = key
            _save_json(cp, cfg)
        except Exception:
            pass
        try:
            st = get_jarvis_state().state
        except Exception:
            return
        self._state = st
        self.core._state = st
        self.state_label.setText(str(getattr(st, "value", st)).upper())
        self.core.update()

    def apply_theme(self, theme, accent):
        self._theme = theme
        self._accent = accent
        self._apply_styles()
        if hasattr(self.core, "apply_theme"):
            self.core.apply_theme(theme, accent)

    def apply_core_theme(self, core_theme):
        self._core_theme = core_theme
        idx = self.core_selector.findData(resolve_core_theme(core_theme))
        if idx >= 0:
            self.core_selector.setCurrentIndex(idx)
        if hasattr(self.core, "apply_core_theme"):
            self.core.apply_core_theme(core_theme)


_EC_STYLESHEET = """
QLabel#ecTitle {
    font-size: 20px; font-weight: 900; letter-spacing: 5px; color: #fbbf24;
}
QLabel#ecState {
    font-size: 14px; font-weight: 700; letter-spacing: 3px; color: #f8fafc;
}
QLabel#ecInfo {
    font-size: 11px; color: #94a3b8;
}
"""
