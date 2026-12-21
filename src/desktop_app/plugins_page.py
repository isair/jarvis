"""Local plugin import. The daemon sees ordinary skills and explicitly approved MCPs."""
from copy import deepcopy
import json
from pathlib import Path
import re

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QListWidget, QMessageBox,
    QPlainTextEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from jarvis.debug import debug_log
from jarvis.memory.document_files import open_document_file
from jarvis.skills import PACKAGE_ERRORS, SkillSession


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError('Duplicate field')
        result[name] = value
    return result


def _name(value):
    return isinstance(value, str) and re.fullmatch('[a-z0-9][a-z0-9-]{0,63}', value)


def _server(spec):
    if not isinstance(spec, dict) or spec.keys() - {'command', 'args'}:
        raise ValueError('Only command and args are supported')
    command, args = spec.get('command'), spec.get('args', [])
    if (not isinstance(command, str) or not command.strip() or command != command.strip()
            or not isinstance(args, list) or len(args) > 64
            or any(not isinstance(s, str) or len(s) > 2048 or not s.isprintable()
                   for s in [command, *args])):
        raise ValueError('Invalid command or arguments')
    return {'transport': 'stdio', 'command': command, 'args': args}


def _validate(manifest, root):
    if not isinstance(manifest, dict) or manifest.keys() - {'name', 'description', 'skills', 'mcpServers'}:
        raise ValueError('Unsupported plugin fields')
    name, description = manifest.get('name'), manifest.get('description')
    skills, servers = manifest.get('skills', []), manifest.get('mcpServers', {})
    if (not root.is_absolute() or '..' in root.parts or not _name(name)
            or not isinstance(description, str) or not description.strip()
            or not description.isprintable() or len(description) > 512
            or not isinstance(skills, list) or len(skills) > 64
            or not isinstance(servers, dict) or len(servers) > 16 or not (skills or servers)):
        raise ValueError('Invalid plugin')
    for relative in skills:
        if (not isinstance(relative, str) or not relative.isprintable() or len(relative) > 512
                or '\\' in relative or ':' in relative
                or any(part in ('', '.', '..') or part.endswith((' ', '.')) for part in relative.split('/'))):
            raise ValueError('Invalid package path')
    if len(set(skills)) != len(skills):
        raise ValueError('Duplicate package')
    for key, spec in servers.items():
        if not _name(key):
            raise ValueError('Invalid server name')
        _server(spec)


def read_plugin(root: Path):
    with open_document_file(root / 'jarvis-plugin.json') as stream:
        data = stream.read(65537)
    if len(data) > 65536:
        raise ValueError('Manifest exceeds 64 KiB')
    manifest = json.loads(data.decode('utf-8'), object_pairs_hook=_unique)
    _validate(manifest, root)
    for relative in manifest.get('skills', []):
        SkillSession.metadata(str(root / relative))
    return manifest


def _label(text=''):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    return label


class ServerReview(QDialog):
    def __init__(self, name, spec, parent):
        super().__init__(parent)
        self.setWindowTitle('Allow MCP server?')
        self.setMinimumWidth(440)
        layout = QVBoxLayout(self)
        layout.addWidget(_label(f'Allow {name} to run with your permissions? It can access files, '
                                'environment variables and the network. Only allow commands you trust.'))
        self.command = QPlainTextEdit()
        self.command.setReadOnly(True)
        self.command.setPlainText(json.dumps(spec, indent=2, ensure_ascii=True))
        layout.addWidget(self.command)
        layout.addWidget(_label('Jarvis resolves commands on your system and expands ~ in arguments. '
                                'After you save and restart, Jarvis can use this server’s tools without asking again, '
                                'even when Local Skills is off.'))
        buttons = QHBoxLayout()
        cancel = QPushButton('Cancel')
        cancel.setDefault(True)
        cancel.clicked.connect(self.reject)
        allow = QPushButton('Allow server')
        allow.setAutoDefault(False)
        allow.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(allow)
        layout.addLayout(buttons)


class PluginsPage(QScrollArea):
    def __init__(self, window, saved):
        super().__init__()
        self.settings = window
        self.records = {}
        # Use a config snapshot. Opening Settings never re-reads a plugin directory.
        for name, record in (saved.items() if isinstance(saved, dict) else ()):
            try:
                root = Path(record['root'])
                manifest = record['manifest']
                _validate(manifest, root)
                if (name != manifest['name'] or not isinstance(record['approved'], list)
                        or not isinstance(record['owned'], list)
                        or not set(record['approved']) <= manifest.get('mcpServers', {}).keys()
                        or not set(record['owned']) <= set(manifest.get('skills', []))):
                    raise ValueError
                self.records[name] = deepcopy(record)
            except (KeyError, TypeError, ValueError):
                debug_log('Invalid plugin registration skipped', 'settings')
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        layout.addWidget(_label('Install a trusted folder containing jarvis-plugin.json. '
                                'Skills follow the Local Skills switch. Each server needs separate approval.'))
        self.install = QPushButton('Install folder')
        self.install.setObjectName('primary')
        self.install.clicked.connect(self.choose)
        self.remove = QPushButton('Uninstall')
        self.remove.clicked.connect(self.uninstall)
        row = QHBoxLayout()
        row.addWidget(self.install)
        row.addStretch()
        row.addWidget(self.remove)
        layout.addLayout(row)
        self.list = QListWidget()
        self.list.setAccessibleName('Installed plugins')
        self.list.setMinimumHeight(90)
        self.list.setMaximumHeight(130)
        layout.addWidget(self.list)
        self.details = _label()
        layout.addWidget(self.details)
        self.servers = QComboBox()
        self.servers.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.servers.setAccessibleName('Optional MCP servers')
        self.review = QPushButton('Review server')
        self.review.clicked.connect(self.approve)
        self.revoke = QPushButton('Revoke access')
        self.revoke.clicked.connect(self.revoke_access)
        row = QHBoxLayout()
        row.addWidget(self.servers, 1)
        row.addWidget(self.review)
        row.addWidget(self.revoke)
        layout.addLayout(row)
        self.status = _label()
        layout.addWidget(self.status)
        layout.addStretch()
        self.setWidget(body)
        self.list.currentTextChanged.connect(self.select)
        self.servers.currentTextChanged.connect(self.update_status)
        window.skills.removed.connect(self.forget_skill)
        self.refresh()

    def refresh(self, name=None):
        self.list.clear()
        self.list.addItems(list(self.records))
        self.list.setCurrentRow(list(self.records).index(name) if name in self.records else 0)
        self.select()

    def choose(self):
        folder = QFileDialog.getExistingDirectory(
            self, 'Choose a trusted plugin folder', '',
            QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontResolveSymlinks)
        if not folder:
            return
        root = Path(folder)
        try:
            manifest = read_plugin(root)
        except PACKAGE_ERRORS:
            QMessageBox.warning(self, 'Cannot install plugin', 'Check jarvis-plugin.json and the listed '
                                'SKILL.md packages. Links, hooks and unsupported fields are rejected.')
            return
        name = manifest['name']
        skills = manifest.get('skills', [])
        page = self.settings.skills
        if name in self.records or any(str(root / s) in page.installed for s in skills):
            QMessageBox.warning(self, 'Already installed', 'The plugin name or a listed skill is already installed.')
            return
        self.records[name] = {'root': str(root), 'manifest': manifest, 'owned': list(skills), 'approved': []}
        page.installed.update({str(root / s): True for s in skills})
        page.refresh()
        self.refresh(name)
        debug_log('Plugin staged without server permissions', 'settings')

    def select(self):
        record = self.records.get(self.list.currentItem().text()) if self.list.currentItem() else None
        self.remove.setEnabled(bool(record))
        self.servers.clear()
        servers = {}
        if record:
            manifest = record['manifest']
            servers = manifest.get('mcpServers', {})
            names = ', '.join(Path(s).name for s in record['owned']) or 'None'
            self.details.setText(f"{manifest['description']}\n{record['root']}\nSkills: {names}")
        else:
            self.details.setText('No plugins installed.')
        self.servers.addItems(list(servers))
        for widget in (self.servers, self.status):
            widget.setVisible(bool(servers))
        self.update_status()

    def _owns_server(self, record, name):
        return (name in record['approved']
                and self.settings._mcp_configs.get(name) == _server(record['manifest']['mcpServers'][name]))

    def update_status(self):
        name = self.servers.currentText()
        approved = bool(name) and self._owns_server(self.records[self.list.currentItem().text()], name)
        self.revoke.setVisible(approved)
        self.review.setVisible(bool(name) and not approved)
        self.review.setEnabled(bool(name) and name not in self.settings._mcp_configs)
        if not name:
            return
        if name not in self.settings._mcp_configs:
            self.status.setText('Not approved. Review the command before allowing it.')
        elif approved:
            self.status.setText('Approved. Save and restart Jarvis to apply changes.')
        else:
            self.status.setText('This name is already in use. Manage the existing server in MCP Servers.')

    def approve(self):
        name = self.servers.currentText()
        if not name or name in self.settings._mcp_configs:
            return
        record = self.records[self.list.currentItem().text()]
        spec = _server(record['manifest']['mcpServers'][name])
        if ServerReview(name, spec, self).exec() != QDialog.DialogCode.Accepted:
            return
        self.forget_server(name)
        record['approved'].append(name)
        self.settings._mcp_configs[name] = spec
        self.settings._mcp_search.clear()
        self.settings._refresh_mcp_list(name)
        self.update_status()
        debug_log('Approved one plugin server for the staged configuration', 'settings')

    def revoke_access(self):
        name = self.servers.currentText()
        if name and self._owns_server(self.records[self.list.currentItem().text()], name):
            self.settings.remove_mcp_server(name)
            self.update_status()

    def forget_server(self, name):
        for record in self.records.values():
            if name in record['approved']:
                record['approved'].remove(name)

    def forget_skill(self, source):
        for record in self.records.values():
            record['owned'] = [s for s in record['owned'] if str(Path(record['root']) / s) != source]
        self.select()

    def uninstall(self):
        record = self.records.pop(self.list.currentItem().text())
        for relative in record['owned']:
            self.settings.skills.installed.pop(str(Path(record['root']) / relative), None)
        for name in record['approved']:
            if self._owns_server(record, name):
                del self.settings._mcp_configs[name]
        self.settings.skills.refresh()
        self.settings._refresh_mcp_list()
        self.refresh()
        debug_log('Plugin removal staged. Original files retained.', 'settings')
