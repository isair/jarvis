"""Trusted controls outside the web page for both desktop daemon modes."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from .themes import apply_theme


class BrowserControls(QDialog):
    def __init__(self, root):
        super().__init__()
        self.root = root
        self.current = None
        self.setWindowTitle("Jarvis Browser")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
        apply_theme(self)
        layout = QVBoxLayout(self)
        self.status = QLabel()
        layout.addWidget(self.status)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        layout.addWidget(self.details)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.stop = QPushButton("Stop")
        self.take = QPushButton("Take over")
        self.allow = QPushButton("Allow once")
        for button in (self.stop, self.take, self.allow):
            button.setAutoDefault(False)
            row.addWidget(button)
        self.stop.clicked.connect(self.reject)
        self.take.clicked.connect(lambda: self.respond("manual"))
        self.allow.clicked.connect(lambda: self.respond(self.current[1] + ".allow"))
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(200)

    def reject(self):
        self.respond("stop")

    def respond(self, action):
        if self.current:
            try:
                (self.current[0] / action).touch()
            except OSError:
                pass  # The request expired.
        if action == "manual":
            self.status.setText("Wait for Jarvis to finish the current operation before interacting.")
            self.allow.hide()
            self.details.hide()
            self.take.hide()
            self.stop.setText("Stop")
            return
        self.hide()

    def poll(self):
        try:
            request = next(self.root.glob("*/request"), None)
            if request is None:
                self.current = None
                self.hide()
                return
            token, mode, detail = json.loads(request.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if self.current == (request.parent, token):
            return
        self.current = request.parent, token
        if mode != "manual" and (request.parent / "manual").exists():
            return
        confirm = mode == "confirm"
        manual = mode == "manual"
        self.status.setText(
            {
                "confirm": "Allow this action once? Check the site and details below.",
                "install": "Downloading Chromium for Jarvis…",
                "blocked": "Site blocked access. Take over within 12 seconds or Jarvis will close the browser.",
                "working": "Jarvis is browsing. Take over before interacting.",
                "manual": "You have control. Finish closes Chromium. Limit of 15 minutes.",
            }[mode]
        )
        if isinstance(detail, dict):
            detail = "\n\n".join(
                f"{label}\n{json.dumps(value, ensure_ascii=False)}"
                for label, value in detail.items()
            )
        self.details.setPlainText(detail)
        self.details.setVisible(confirm)
        self.allow.setVisible(confirm)
        self.take.setVisible(not manual and mode != "install")
        self.stop.setText("Finish" if manual else "Deny" if confirm else "Stop")
        self.adjustSize()
        self.show()
        self.stop.setFocus()


def start_browser_controls():
    directory = TemporaryDirectory(prefix="jarvis-browser-")
    os.environ["JARVIS_BROWSER_CONTROLS"] = directory.name
    controls = BrowserControls(Path(directory.name))
    controls.directory = directory
    return controls
