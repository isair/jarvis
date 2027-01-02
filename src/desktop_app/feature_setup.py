"""Shared opt-in controls for first setup and desktop updates."""

import sys

from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from desktop_app.mcp_catalogue import CATALOGUE_BY_NAME
from desktop_app.themes import apply_theme
from jarvis import config
from jarvis.debug import debug_log

BROWSER = "browser_enabled"
TEXTEDIT = "textedit_find_phrase"


def is_macos():
    return sys.platform == "darwin"


def available():
    return (BROWSER, TEXTEDIT) if is_macos() else (BROWSER,)


def remember(path, keys):
    """Acknowledgements contain feature identifiers only and never grant access."""
    try:
        seen = config.read_config_for_update(path)
        if all(seen.get(key) is True for key in keys):
            return
        seen.update(dict.fromkeys(keys, True))
        if not config._save_json(path, seen):
            raise OSError
    except (OSError, ValueError, RecursionError):
        debug_log("Could not remember optional setup choices", "setup")


def history_path(path):
    return path.with_name(path.name + ".setup.json")


class FeatureChoices(QWidget):
    def __init__(self, path, original, keys):
        super().__init__()
        self.path = path
        self.keys = keys
        self.original = {key: original[key] for key in keys if key in original}
        self.browser_check = self.textedit_check = self.phrase = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 8, 6)
        layout.setSpacing(8)

        def explain(text):
            label = QLabel(text)
            label.setWordWrap(True)
            layout.addWidget(label)

        if BROWSER in keys:
            self.browser_check = QCheckBox("Enable Chromium Browser (experimental)")
            self.browser_check.setChecked(original.get(BROWSER) is True)
            layout.addWidget(self.browser_check)
            explain(
                "Use a local model to browse by voice or chat in a separate, persistent profile. "
                "Sites receive requests and your model sees page text. Web Search enables site discovery. "
                "You can take over. Jarvis asks before downloading Chromium and before sensitive actions."
            )
        if TEXTEDIT in keys:
            if self.browser_check:
                layout.addSpacing(10)
            self.textedit_check = QCheckBox("Find text in TextEdit (experimental)")
            layout.addWidget(self.textedit_check)
            explain(
                "Choose a distinctive phrase and follow it with the words to select. "
                "Keep one saved .txt file in front. For chat, switch to TextEdit within three seconds. "
                "Jarvis finds a unique match locally without sending the document to a model. "
                "Allow Jarvis in System Settings → Privacy & Security → Accessibility."
            )
            self.phrase = QLineEdit()
            self.phrase.setAccessibleName("TextEdit command phrase")
            self.phrase.setPlaceholderText("Command phrase, e.g. Find in TextEdit")
            value = original.get(TEXTEDIT)
            if isinstance(value, str):
                self.phrase.setText(value)
            self.textedit_check.setChecked(bool(self.phrase.text().strip()))
            self.phrase.setVisible(self.textedit_check.isChecked())
            self.textedit_check.toggled.connect(self.phrase.setVisible)
            layout.addWidget(self.phrase)
        servers = original.get("mcps")
        if isinstance(servers, dict):
            names = [
                CATALOGUE_BY_NAME[name].display_name
                for name in ("chrome-devtools", "macos")
                if name in servers
            ]
            if names:
                layout.addSpacing(8)
                explain(
                    "Separate tools in Settings → MCP Servers include " + ", ".join(names)
                    + ". These choices do not change their permissions."
                )
        layout.addStretch()

    def save(self):
        changes = {}
        if self.browser_check:
            enabled = self.browser_check.isChecked()
            if enabled != (self.original.get(BROWSER) is True):
                changes[BROWSER] = enabled
        if self.textedit_check:
            phrase = (
                self.phrase.text().strip() if self.textedit_check.isChecked() else ""
            )
            if self.textedit_check.isChecked() and not phrase:
                QMessageBox.warning(
                    self,
                    "Choose a command",
                    "Enter a phrase for TextEdit or untick the option.",
                )
                self.phrase.setFocus()
                return False
            original = self.original.get(TEXTEDIT)
            if phrase != (original.strip() if isinstance(original, str) else ""):
                changes[TEXTEDIT] = phrase
        if changes:
            try:
                latest = config.read_config_for_update(self.path)
                for key, value in changes.items():
                    if (key in latest) != (key in self.original) or latest.get(
                        key
                    ) != self.original.get(key):
                        QMessageBox.warning(
                            self,
                            "Settings changed",
                            "Reopen setup to review your current choices.",
                        )
                        return False
                    if value:
                        latest[key] = value
                    else:
                        latest.pop(key, None)
                if not config._save_json(self.path, latest):
                    raise OSError
            except (OSError, ValueError, RecursionError):
                debug_log("Cannot save optional setup choices", "setup")
                QMessageBox.warning(
                    self, "Unable to save", "Check your settings file and try again."
                )
                return False
            self.original = {key: latest[key] for key in self.keys if key in latest}
            debug_log("Saved optional setup choices", "setup")
        remember(history_path(self.path), self.keys)
        return True


class FeatureDialog(QDialog):
    def __init__(self, features):
        super().__init__()
        self.features = features
        self.setWindowTitle("New in Jarvis")
        apply_theme(self)
        layout = QVBoxLayout(self)
        title = QLabel("New optional features")
        title.setObjectName("title")
        layout.addWidget(title)
        intro = QLabel(
            "Choose what to enable. You can change these options in Settings → Features at any time."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(features)
        layout.addWidget(scroll, 1)
        buttons = QHBoxLayout()
        self.skip_button = QPushButton("Keep current settings")
        self.skip_button.clicked.connect(self.reject)
        buttons.addWidget(self.skip_button)
        self.save_button = QPushButton("Save choices")
        self.save_button.setObjectName("primary")
        self.save_button.setEnabled(False)
        for option in (features.browser_check, features.textedit_check):
            if option is not None:
                option.toggled.connect(self.refresh_save)
        self.save_button.clicked.connect(self.accept)
        buttons.addWidget(self.save_button)
        layout.addLayout(buttons)
        self.resize(550, 205 + 130 * len(features.keys))

    def refresh_save(self):
        options = (self.features.browser_check, self.features.textedit_check)
        self.save_button.setEnabled(
            any(option.isChecked() for option in options if option is not None)
        )

    def accept(self):
        if self.save_button.isEnabled() and self.features.save():
            super().accept()

    def reject(self):
        remember(history_path(self.features.path), self.features.keys)
        super().reject()


def show_new_features():
    """Offer each supported feature once without blocking normal listener startup."""
    try:
        path = config.get_config_path()
        current = config.read_config_for_update(path)
        history = history_path(path)
        seen = config.read_config_for_update(history)
        keys = [
            key
            for key in available()
            if key not in current and seen.get(key) is not True
        ]
        configured = [
            key for key in available() if key in current and seen.get(key) is not True
        ]
        if configured:
            remember(history, configured)
        if keys:
            dialog = FeatureDialog(FeatureChoices(path, current, keys))
            dialog.show()
            debug_log("Showing optional desktop setup", "setup")
            return dialog
    except (OSError, ValueError, RecursionError):
        debug_log("Skipping optional setup due to unreadable settings", "setup")
    return None
