"""A plugin grants only named skill packages and separately approved commands."""
import json

import pytest
from PyQt6.QtWidgets import QFileDialog, QMessageBox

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

    def review(dialog):
        dialog.show()
        qapp.processEvents()
        assert dialog.command.isReadOnly()
        assert 'example-server' in dialog.command.toPlainText()
        dialog.reject()
        return dialog.result()

    monkeypatch.setattr(ServerReview, 'exec', review)
    window.plugins.review.click()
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
