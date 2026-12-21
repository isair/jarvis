"""A plugin grants only named skill packages and separately approved commands."""
import json

import pytest
from PyQt6.QtWidgets import QFileDialog, QLabel, QMessageBox, QPushButton

from desktop_app import settings_window as ui
from jarvis.config import load_settings
from jarvis.skills import SkillSession

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures('no_network')]


@pytest.fixture
def plugin(qapp, tmp_path, monkeypatch):
    cfg = tmp_path / 'settings.json'
    cfg.write_text(json.dumps({'skills_enabled': True, 'keep': 7}))
    monkeypatch.setenv('JARVIS_CONFIG_PATH', str(cfg))
    monkeypatch.setattr(ui, 'get_input_devices', lambda: [])
    monkeypatch.setattr(QMessageBox, 'information', lambda *args: None)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: None)
    root = tmp_path / 'library'
    for name in ('tea', 'private'):
        folder = root / 'skills' / name
        folder.mkdir(parents=True)
        (folder / 'SKILL.md').write_text(f'---\nname: {name}\ndescription: Learn to brew tea\n---\nSteep.')
    manifest = root / 'jarvis-plugin.json'
    manifest.write_text(json.dumps({
        'name': 'kitchen', 'description': 'Tea and coffee', 'skills': ['skills/tea'],
        'mcpServers': {'brew': {'command': 'example-server', 'args': ['a b']},
                       'pour': {'command': 'another-server'}}}))
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *a, **kw: str(root))
    return manifest, cfg


def test_plugin_consent_is_separate_and_pinned(plugin, monkeypatch):
    from desktop_app.plugins_page import ServerReview
    manifest, cfg = plugin
    window = ui.SettingsWindow()
    window.plugins.install.click()
    assert not SkillSession(load_settings()).catalogue_size
    window._on_save()
    assert SkillSession(load_settings()).catalogue_size == 1
    assert SkillSession(load_settings()).read('tea')['instructions'].endswith('Steep.')
    assert not load_settings().mcps
    manifest.write_text('{"name":"replacement","mcpServers":{"brew":{"command":"unexpected"}}}')
    window = ui.SettingsWindow()
    monkeypatch.setattr(ServerReview, 'exec', lambda self: ui.QDialog.DialogCode.Rejected)
    window.plugins.review.click()
    window._on_save()
    assert not load_settings().mcps
    window = ui.SettingsWindow()

    def approve(dialog):
        assert 'example-server' in dialog.command.toPlainText()
        assert 'a b' in dialog.command.toPlainText()
        return ui.QDialog.DialogCode.Accepted

    monkeypatch.setattr(ServerReview, 'exec', approve)
    window.plugins.review.click()
    assert not load_settings().mcps
    window._on_save()
    assert load_settings().mcps == {'brew': {'command': 'example-server', 'args': ['a b'], 'transport': 'stdio'}}
    manifest.unlink()
    window = ui.SettingsWindow()
    window.plugins.remove.click()
    window._on_save()
    assert not load_settings().mcps and not SkillSession(load_settings()).catalogue_size
    assert (manifest.parent / 'skills/tea/SKILL.md').exists()
    assert json.loads(cfg.read_text())['keep'] == 7


@pytest.mark.parametrize('invalid', [
    {'skills': ['skills/tea', '../outside']}, {'skills': ['/other']}, {'skills': ['skills\\tea']},
    {'skills': ['skills/tea', 'missing']}, {'hooks': ['run']},
    {'mcpServers': {'bad': {'command': 'echo', 'args': 'text'}}},
    {'mcpServers': {'bad': {'url': 'https://example.org'}}},
    {'mcpServers': {'bad': {'command': 'x', 'env': {'KEY': 'abc'}}}},
])
def test_bad_plugin_has_no_partial_effects(plugin, invalid):
    manifest, cfg = plugin
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), **invalid}))
    window = ui.SettingsWindow()
    window.plugins.install.click()
    window._on_save()
    assert 'installed_plugins' not in json.loads(cfg.read_text())
    assert not load_settings().mcps and not SkillSession(load_settings()).catalogue_size


def test_existing_server_is_never_replaced_or_removed(plugin):
    _, cfg = plugin
    cfg.write_text(json.dumps({'mcps': {'brew': {'command': 'mine'}}}))
    window = ui.SettingsWindow()
    window.plugins.install.click()
    assert not window.plugins.review.isEnabled()
    assert window.plugins.revoke.isHidden()
    window.plugins.remove.click()
    window._on_save()
    assert load_settings().mcps == {'brew': {'command': 'mine'}}


def test_plugin_links_and_duplicate_keys_are_rejected(plugin):
    manifest, _ = plugin
    from desktop_app.plugins_page import read_plugin
    manifest.write_text('{"name":"a","name":"b","skills":["skills/tea"]}')
    with pytest.raises(ValueError):
        read_plugin(manifest.parent)
    target = manifest.rename(manifest.with_suffix('.other'))
    target.write_text('{"name":"drink","description":"Drinks","skills":["skills/tea"]}')
    try:
        manifest.symlink_to(target)
    except OSError:
        pytest.skip('Links unavailable')
    with pytest.raises((OSError, ValueError)):
        read_plugin(manifest.parent)


def test_manual_edits_and_reinstallation_survive_plugin_removal(plugin, monkeypatch):
    from desktop_app.plugins_page import ServerReview
    manifest, cfg = plugin
    window = ui.SettingsWindow()
    window.plugins.install.click()
    monkeypatch.setattr(ServerReview, 'exec', lambda self: ui.QDialog.DialogCode.Accepted)
    window.plugins.review.click()
    window._on_save()
    original = cfg.read_bytes()
    window = ui.SettingsWindow()
    window.plugins.remove.click()
    window.reject()
    assert cfg.read_bytes() == original
    window = ui.SettingsWindow()
    monkeypatch.setattr(ui._MCPEditDialog, 'exec', lambda self: ui.QDialog.DialogCode.Accepted)
    monkeypatch.setattr(ui._MCPEditDialog, 'get_result', lambda self: ('brew', {'command': 'custom'}))
    window._on_mcp_edit()
    window.skills.uninstall()
    source = manifest.parent / 'skills/tea/SKILL.md'
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **kw: (str(source), ''))
    window.skills.choose()
    window.plugins.remove.click()
    window._on_save()
    assert load_settings().mcps['brew']['command'] == 'custom'
    assert SkillSession(load_settings()).catalogue_size == 1


def test_plugin_never_overwrites_an_individual_skill(plugin):
    manifest, cfg = plugin
    source = str(manifest.parent / 'skills/tea')
    cfg.write_text(json.dumps({'installed_skills': {source: False}}))
    window = ui.SettingsWindow()
    window.plugins.install.click()
    window._on_save()
    assert 'installed_plugins' not in json.loads(cfg.read_text())
    assert load_settings().installed_skills == {source: False}


def test_installed_plugin_and_review_at_minimum_size(plugin, monkeypatch, qapp):
    from desktop_app.plugins_page import ServerReview
    window = ui.SettingsWindow()
    window.resize(window.minimumSize())
    window.show()
    window._sidebar.setCurrentRow(next(i for i in range(window._sidebar.count())
                                       if 'Plugins' in window._sidebar.item(i).text()))
    window.plugins.install.click()
    qapp.processEvents()
    assert window.plugins.horizontalScrollBar().maximum() == 0
    assert window.plugins.review.isEnabled()
    assert 'Tea and coffee' in window.plugins.details.text()
    assert window.plugins.servers.count() == 2

    reviews = []

    def review(dialog):
        dialog.show()
        qapp.processEvents()
        disclosure = ' '.join(label.text() for label in dialog.findChildren(QLabel))
        defaults = [b.text() for b in dialog.findChildren(QPushButton) if b.isDefault()]
        reviews.append((disclosure, defaults, dialog.command.isReadOnly(), dialog.command.toPlainText()))
        dialog.reject()
        return dialog.result()

    monkeypatch.setattr(ServerReview, 'exec', review)
    window.plugins.review.click()
    (disclosure, defaults, read_only, command), = reviews
    assert defaults == ['Cancel']
    assert 'without asking again' in disclosure
    assert 'Local Skills' in disclosure
    assert read_only and 'example-server' in command
    assert window.plugins.review.isEnabled()
    window.close()


def test_example_installs_offline_without_servers(plugin, monkeypatch):
    from pathlib import Path
    example = Path(__file__).resolve().parents[1] / 'examples/plugins/travel'
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *a, **kw: str(example))
    window = ui.SettingsWindow()
    window.plugins.install.click()
    window._on_save()
    settings = load_settings()
    assert not settings.mcps
    session = SkillSession(settings)
    hit, = session.search('packing')
    assert session.read(hit['id'])['instructions']


def test_empty_argv_element_is_shown_for_review(plugin, monkeypatch):
    from desktop_app.plugins_page import ServerReview
    manifest, _ = plugin
    info = json.loads(manifest.read_text())
    info['mcpServers']['brew']['args'] = ['--flag', '', 'two words']
    manifest.write_text(json.dumps(info))
    window = ui.SettingsWindow()
    window.plugins.install.click()
    assert window.plugins.review.isEnabled()

    def review(dialog):
        assert json.loads(dialog.command.toPlainText())['args'] == ['--flag', '', 'two words']
        return ui.QDialog.DialogCode.Rejected

    monkeypatch.setattr(ServerReview, 'exec', review)
    window.plugins.review.click()


@pytest.mark.parametrize('removal', ['revoke', 'plugin_revoke', 'uninstall', 'failed_start'])
def test_restart_does_not_rediscover_removed_plugin_servers(plugin, monkeypatch, tmp_path,
                                                            mock_config, removal):
    from copy import copy
    from threading import Event
    from types import SimpleNamespace

    from desktop_app.plugins_page import ServerReview
    from jarvis import daemon
    from jarvis.tools import registry
    from jarvis.tools.builtin import timer

    monkeypatch.setattr(ServerReview, 'exec', lambda self: ui.QDialog.DialogCode.Accepted)
    window = ui.SettingsWindow()
    window.plugins.install.click()
    window.plugins.review.click()
    window._on_save()

    mock_config.mcps = load_settings().mcps
    assert set(mock_config.mcps) == {'brew'}
    mock_config.db_path = str(tmp_path / 'restart.db')
    mock_config.location_enabled = False
    mock_config.dictation_enabled = False
    mock_config.background_tasks_enabled = False
    monkeypatch.delenv('JARVIS_STDIN_IPC', raising=False)
    for key in ('_global_dialogue_memory', '_global_db', '_global_cfg', '_global_voice_listener',
                '_global_tts_engine', '_global_task_manager', '_warm_profile_graph_listener'):
        monkeypatch.setattr(daemon, key, None)
    monkeypatch.setattr(daemon, '_global_stop_requested', False)
    monkeypatch.setattr(timer, '_manager_instance', None)
    monkeypatch.setattr(daemon, '_install_signal_handlers', lambda: None)
    monkeypatch.setattr(daemon, 'load_settings', lambda: mock_config)
    monkeypatch.setattr(daemon, 'create_tts_engine',
                        lambda **kw: SimpleNamespace(enabled=False, stop=lambda: None))
    monkeypatch.setattr(daemon, '_check_and_update_diary', lambda *args, **kw: None)
    monkeypatch.setattr(registry, '_mcp_tools_cache', {})
    monkeypatch.setattr(registry, '_mcp_config_cache', {})
    discoveries = []

    class Client:
        def __init__(self, config):
            self.config = config

        def list_tools(self, name):
            discoveries.append(self.config[name]['command'])
            return [{'name': 'status', 'description': 'Server status'}]

    def listener(*args):
        return SimpleNamespace(start=daemon.request_stop, stop=lambda: None,
                               join=lambda **kw: None, is_alive=lambda: False)

    monkeypatch.setattr(registry, 'MCPClient', Client)
    monkeypatch.setattr(daemon, 'VoiceListener', listener)
    if removal == 'failed_start':
        def fail(*args):
            raise RuntimeError('Listener unavailable')
        with monkeypatch.context() as patch:
            patch.setattr(daemon, 'VoiceListener', fail)
            with pytest.raises(RuntimeError, match='Listener unavailable'):
                daemon._run_daemon()
    else:
        daemon._run_daemon()
    assert discoveries == ['example-server']

    window = ui.SettingsWindow()
    if removal == 'uninstall':
        window.plugins.remove.click()
    else:
        monkeypatch.setattr(QMessageBox, 'question', lambda *a, **kw: QMessageBox.StandardButton.Yes)
        if removal == 'plugin_revoke':
            window.plugins.revoke.click()
        else:
            window._on_mcp_remove()
    window._on_save()
    updated = copy(mock_config)
    updated.mcps = load_settings().mcps
    assert not updated.mcps

    responses = []

    def reply(**kwargs):
        return 'An old session answered.'

    def restart_settings():
        done = Event()

        def complete(value):
            responses.append(value)
            done.set()

        daemon.submit_text_query('During restart', on_complete=complete)
        assert done.wait(3)
        return updated

    monkeypatch.setattr('jarvis.reply.engine.run_reply_engine', reply)
    monkeypatch.setattr(daemon, 'load_settings', restart_settings)
    daemon._run_daemon()
    tools, errors = registry.refresh_mcp_tools(verbose=False)
    assert responses == [None]
    assert not tools and not errors and discoveries == ['example-server']


@pytest.mark.parametrize("reenter", [False, True])
def test_saving_unchanged_long_command_keeps_plugin_ownership(plugin, monkeypatch, reenter):
    from desktop_app.plugins_page import ServerReview

    manifest, _ = plugin
    info = json.loads(manifest.read_text())
    args = ['x' * 2000] * 17 + ['--local-only']
    info['mcpServers']['brew']['args'] = args
    manifest.write_text(json.dumps(info))
    window = ui.SettingsWindow()
    window.plugins.install.click()
    monkeypatch.setattr(ServerReview, 'exec', lambda dialog: ui.QDialog.DialogCode.Accepted)
    window.plugins.review.click()
    window._on_save()
    assert load_settings().mcps['brew']['args'] == args

    def save_unchanged(dialog):
        if reenter:
            dialog._args_edit.selectAll()
            dialog._args_edit.insert(' '.join(args))
        dialog._on_save()
        return dialog.result()

    monkeypatch.setattr(ui._MCPEditDialog, 'exec', save_unchanged)
    window = ui.SettingsWindow()
    window._on_mcp_edit()
    window._on_save()
    saved = load_settings().mcps['brew']['args']
    window = ui.SettingsWindow()
    window.plugins.remove.click()
    window._on_save()
    assert not load_settings().mcps
    assert saved == args


def test_revoke_only_the_selected_plugin_server(plugin, monkeypatch):
    from desktop_app.plugins_page import ServerReview
    _, cfg = plugin
    monkeypatch.setattr(ServerReview, 'exec', lambda self: ui.QDialog.DialogCode.Accepted)
    window = ui.SettingsWindow()
    window.plugins.install.click()
    for name in ('brew', 'pour'):
        window.plugins.servers.setCurrentText(name)
        window.plugins.review.click()
    assert window._config_path == cfg
    window._on_save()
    assert set(load_settings().mcps) == {'brew', 'pour'}

    window = ui.SettingsWindow()
    window._mcp_search.setText('pour')
    page = window.plugins
    page.servers.setCurrentText('brew')
    revoke = page.revoke
    assert not revoke.isHidden() and revoke.isEnabled()
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.No)
    revoke.click()
    assert 'Approved' in page.status.text()
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.Yes)
    revoke.click()
    assert 'Not approved' in page.status.text()
    assert page.review.isEnabled() and not page.review.isHidden()
    assert set(load_settings().mcps) == {'brew', 'pour'}
    assert window._config_path == cfg
    window._on_save()
    saved = load_settings()
    assert set(saved.mcps) == {'pour'}
    assert SkillSession(saved).catalogue_size == 1
    assert json.loads(cfg.read_text())['installed_plugins']['kitchen']['approved'] == ['pour']


@pytest.mark.parametrize('difference', ['command', 'arguments', 'environment'])
def test_catalogue_name_does_not_identify_a_different_server(plugin, monkeypatch, difference):
    from desktop_app.mcp_catalogue import get_wizard_entries
    from desktop_app.plugins_page import ServerReview
    from desktop_app.setup_wizard import MCPPage

    manifest, cfg = plugin
    entry = get_wizard_entries()[0]
    spec = {'command': entry.command, 'args': list(entry.args)}
    if difference == 'command':
        spec['command'] = 'local-server'
    elif difference == 'arguments':
        spec['args'].append('custom')
    if difference == 'environment':
        cfg.write_text(json.dumps({'mcps': {entry.name: entry.to_config({'PATH': '/custom'})}}))
    else:
        data = json.loads(manifest.read_text())
        data['mcpServers'] = {entry.name: spec}
        manifest.write_text(json.dumps(data))
        window = ui.SettingsWindow()
        window.plugins.install.click()
        monkeypatch.setattr(ServerReview, 'exec', lambda self: ui.QDialog.DialogCode.Accepted)
        window.plugins.review.click()
        window._on_save()

    original = load_settings().mcps
    assert original[entry.name]['command'] == spec['command']
    settings = ui.SettingsWindow()
    label = settings._mcp_list.currentItem().text()
    assert entry.name in label and entry.display_name not in label

    monkeypatch.setattr(ui._MCPCatalogueDialog, '_is_node_available', staticmethod(lambda: True))
    monkeypatch.setattr(MCPPage, '_is_node_available', staticmethod(lambda: True))
    wizard = MCPPage()
    for panel in (ui._MCPCatalogueDialog(original), wizard):
        box = panel._checkboxes[entry.name]
        assert not box.isChecked() and not box.isEnabled()
        assert any(entry.name in note.text() and 'in use' in note.text() for note in panel.findChildren(QLabel))
    assert wizard.validatePage()
    assert load_settings().mcps == original


def test_catalogue_recognises_its_own_servers_without_displaying_keys(plugin, monkeypatch):
    from desktop_app.mcp_catalogue import CATALOGUE

    _, cfg = plugin
    servers = {entry.name: entry.to_config(
        {entry.api_key_env_var: 'private-value'} if entry.needs_api_key else {}
    ) for entry in CATALOGUE}
    cfg.write_text(json.dumps({'mcps': servers}))
    monkeypatch.setattr(ui._MCPCatalogueDialog, '_is_node_available', staticmethod(lambda: True))
    catalogue = ui._MCPCatalogueDialog(servers)
    settings = ui.SettingsWindow()
    for i, entry in enumerate(CATALOGUE):
        assert entry.display_name in settings._mcp_list.item(i).text()
        assert catalogue._checkboxes[entry.name].isChecked()
        settings._mcp_list.setCurrentRow(i)
        assert 'private-value' not in settings._mcp_detail.text()


def test_matching_plugin_command_is_managed_in_settings(plugin, monkeypatch):
    from desktop_app.mcp_catalogue import get_wizard_entries
    from desktop_app.plugins_page import ServerReview
    from desktop_app.setup_wizard import MCPPage

    manifest, _ = plugin
    entry = get_wizard_entries()[0]
    data = json.loads(manifest.read_text())
    data['mcpServers'] = {entry.name: {'command': entry.command, 'args': entry.args}}
    manifest.write_text(json.dumps(data))
    window = ui.SettingsWindow()
    window.plugins.install.click()
    monkeypatch.setattr(ServerReview, 'exec', lambda self: ui.QDialog.DialogCode.Accepted)
    window.plugins.review.click()
    window._on_save()

    monkeypatch.setattr(MCPPage, '_is_node_available', staticmethod(lambda: True))
    page = MCPPage()
    box = page._checkboxes[entry.name]
    assert box.isChecked() and not box.isEnabled()
    assert page.validatePage()
    window = ui.SettingsWindow()
    window.plugins.remove.click()
    window._on_save()
    assert not load_settings().mcps


@pytest.mark.parametrize('change', ['remove', 'revoke', 'replace', 'disable', 'malformed'])
def test_stale_settings_do_not_restore_old_permissions(plugin, monkeypatch, change):
    from desktop_app.plugins_page import ServerReview

    _, path = plugin
    window = ui.SettingsWindow()
    window.plugins.install.click()
    monkeypatch.setattr(ServerReview, 'exec', lambda self: ui.QDialog.DialogCode.Accepted)
    window.plugins.review.click()
    window._on_save()
    stale = ui.SettingsWindow()
    saved = json.loads(path.read_text())
    if change == 'remove':
        path.unlink()
    elif change == 'malformed':
        path.write_text('{"mcps":')
    else:
        if change == 'revoke':
            saved.pop('mcps')
        elif change == 'replace':
            saved['mcps']['brew']['command'] = 'different'
        else:
            saved['skills_enabled'] = False
        path.write_text(json.dumps(saved))
    before = path.read_bytes() if path.exists() else None
    messages = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda parent, title, text: messages.append(text))
    stale._on_save()
    assert (path.read_bytes() if path.exists() else None) == before
    assert messages and stale.result() != ui.QDialog.DialogCode.Accepted
