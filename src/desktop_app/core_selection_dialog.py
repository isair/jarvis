"""Dialog for selecting one of the 10 Jarvis energy cores."""

from __future__ import annotations

import os
from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea,
    QWidget, QGridLayout, QFrame,
)

from desktop_app.ai_core_widget import CORE_THEMES
from desktop_app.core_previews import get_preview, ensure_previews
from desktop_app.themes import apply_theme


class CoreSelectionDialog(QDialog):
    core_selected = pyqtSignal(str)

    def __init__(self, current: str = "classic_amber", parent=None, theme="dark_amber", accent=None):
        super().__init__(parent)
        self.setWindowTitle("Select Energy Core")
        self.setMinimumSize(720, 520)
        apply_theme(self, theme, accent)
        self._current = current
        ensure_previews()
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        title = QLabel("Choose your Energy Core")
        title.setStyleSheet("font-size: 18px; font-weight: 700;")
        root.addWidget(title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        grid = QGridLayout(container)
        grid.setSpacing(12)
        i = 0
        for name, info in CORE_THEMES.items():
            card = self._make_card(name, info)
            grid.addWidget(card, i // 3, i % 3)
            i += 1
        scroll.setWidget(container)
        root.addWidget(scroll, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        root.addLayout(btn_row)

    def _make_card(self, name, info):
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        frame.setStyleSheet("border: 1px solid #27272a; border-radius: 10px; padding: 8px;")
        layout = QVBoxLayout(frame)
        # preview
        lbl_img = QLabel()
        lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        p = get_preview(name)
        if p and os.path.exists(p):
            pix = QPixmap(p).scaled(140, 140, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            lbl_img.setPixmap(pix)
        else:
            lbl_img.setText("No preview")
        layout.addWidget(lbl_img)
        name_lbl = QLabel(info["name"])
        name_lbl.setStyleSheet("font-weight: 600;")
        layout.addWidget(name_lbl)
        desc = QLabel(name.replace("_", " ").title())
        desc.setStyleSheet("font-size: 10px; color: #94a3b8;")
        layout.addWidget(desc)
        if name == self._current:
            sel = QLabel("✓ Selected")
            sel.setStyleSheet("color: #22c55e; font-size: 11px; font-weight: 600;")
            layout.addWidget(sel)
        btn = QPushButton("Select")
        btn.clicked.connect(lambda _=False, n=name: self._select(n))
        layout.addWidget(btn)
        return frame

    def _select(self, name):
        self._current = name
        self.core_selected.emit(name)
        self.accept()
