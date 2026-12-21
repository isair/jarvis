"""Manage staged skill references in Settings without modifying local packages."""
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from jarvis.skills import BUNDLED_SKILLS, PACKAGE_ERRORS, SkillSession


class SkillsPage(QWidget):
    removed = pyqtSignal(str)

    def __init__(self, installed, enabled):
        super().__init__()
        self.installed = ({k: v for k, v in installed.items() if isinstance(v, bool)}
                          if isinstance(installed, dict) else {})
        self.enabled = enabled
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        row = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText('Search installed and bundled skills')
        self.search.setClearButtonEnabled(True)
        row.addWidget(self.search)
        choose = QPushButton('Install SKILL.md')
        choose.clicked.connect(self.choose)
        row.addWidget(choose)
        layout.addLayout(row)
        self.list = QListWidget()
        self.list.setAccessibleName('Installed and bundled skills')
        self.list.setMinimumHeight(126)
        self.list.setMaximumHeight(160)
        layout.addWidget(self.list)
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setTextFormat(Qt.TextFormat.PlainText)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.details)
        row = QHBoxLayout()
        self.toggle = QPushButton()
        self.toggle.setObjectName('primary')
        self.toggle.clicked.connect(self.change)
        self.remove = QPushButton('Uninstall')
        self.remove.setToolTip('Remove this registration only. Original files stay in place.')
        self.remove.clicked.connect(self.uninstall)
        row.addWidget(self.toggle)
        row.addWidget(self.remove)
        row.addStretch()
        layout.addLayout(row)
        self.search.textChanged.connect(self.refresh)
        self.list.currentRowChanged.connect(self.select)
        enabled.toggled.connect(self.refresh)
        self.refresh()

    def refresh(self, *_, focus=None):
        self.status.setText(
            'Use trusted instructions in voice and chat. Library folders grant access independently.'
            if self.enabled.isChecked() else
            'Skills are off. You can install them here and switch on Local Skills when ready.')
        query = self.search.text().strip().casefold()
        self.list.clear()
        for source in dict.fromkeys([*self.installed, *BUNDLED_SKILLS]):
            bundled = source in BUNDLED_SKILLS
            name = BUNDLED_SKILLS[source]['name'] if bundled else Path(source).name
            description = BUNDLED_SKILLS[source]['description'] if bundled else ''
            status = ('Enabled' if self.installed[source] else 'Disabled') if source in self.installed else 'Available'
            origin = 'Bundled' if bundled else 'Local'
            if query not in f'{name} {description} {status} {origin}'.casefold():
                continue
            item = QListWidgetItem(f'{name}    ·    {origin}    ·    {status}')
            item.setData(Qt.ItemDataRole.UserRole, source)
            self.list.addItem(item)
            if source == focus:
                self.list.setCurrentItem(item)
        if self.list.currentRow() < 0:
            self.list.setCurrentRow(0)
        self.select()

    def select(self):
        item = self.list.currentItem()
        self.source = item.data(Qt.ItemDataRole.UserRole) if item else None
        installed = self.source in self.installed
        self.remove.setVisible(installed)
        self.remove.setEnabled(installed)
        self.toggle.setEnabled(bool(item))
        self.toggle.setText(('Disable' if self.installed.get(self.source) else 'Enable') if installed else 'Install')
        if not item:
            self.details.setText('No matching skills. Clear the search to see all skills.')
        elif self.source in BUNDLED_SKILLS:
            self.details.setText(BUNDLED_SKILLS[self.source]['description'])
        else:
            self.details.setText(f'{self.source}\nJarvis reads this package in place. Uninstall keeps the files.')

    def choose(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, 'Choose a trusted skill', '', 'Skill package (SKILL.md)',
            options=QFileDialog.Option.DontResolveSymlinks)
        if not filename:
            return
        path = Path(filename)
        try:
            if path.name != 'SKILL.md':
                raise ValueError
            SkillSession.metadata(str(path.parent))
        except PACKAGE_ERRORS:
            QMessageBox.warning(self, 'Invalid skill', 'Choose a regular SKILL.md with a valid name matching '
                                'its folder and a description. Linked files are unsupported.')
            return
        source = str(path.parent)
        self.installed.setdefault(source, True)
        self.search.clear()
        self.refresh(focus=source)

    def change(self):
        self.installed[self.source] = not self.installed.get(self.source, False)
        self.refresh(focus=self.source)

    def uninstall(self):
        self.installed.pop(self.source)
        self.removed.emit(self.source)
        self.refresh()
