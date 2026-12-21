"""Local installs are staged references with no sibling or execution grants."""
import json

import pytest
from PyQt6.QtWidgets import QFileDialog, QPushButton

from desktop_app import settings_window as ui
from jarvis.config import load_settings
from jarvis.skills import SkillSession

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures('no_network')]


@pytest.fixture
def config(qapp, tmp_path, monkeypatch):
    path = tmp_path / 'settings.json'
    path.write_text(json.dumps({'opaque': 'keep', '_config_version': 3}))
    monkeypatch.setenv('JARVIS_CONFIG_PATH', str(path))
    monkeypatch.setattr(ui, 'get_input_devices', lambda: [('', 'Default')])
    monkeypatch.setattr(ui.QMessageBox, 'information', lambda *args: None)
    return path


def package(root, name='tea-guide'):
    folder = root / name
    folder.mkdir(parents=True)
    source = folder / 'SKILL.md'
    source.write_text(f'---\nname: {name}\ndescription: Brewing tea\n---\nWait two minutes.')
    return source


def button(page, name):
    return next(b for b in page.findChildren(QPushButton) if b.text() == name)


def test_install_one_package_pause_and_remove(config, monkeypatch):
    source = package(config.parent)
    package(config.parent, 'secret-neighbour')
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **kw: (str(source), ''))
    window = ui.SettingsWindow()
    page = window.skills
    button(page, 'Install SKILL.md').click()
    assert 'tea-guide' in page.details.text()
    assert not SkillSession(load_settings()).catalogue_size
    window._widgets['skills_enabled'].setChecked(True)
    window._on_save()
    session = SkillSession(load_settings())
    assert session.catalogue_size == 1
    assert 'two minutes' in session.read('tea-guide')['instructions']
    window = ui.SettingsWindow()
    button(window.skills, 'Disable').click()
    window._on_save()
    assert not SkillSession(load_settings()).catalogue_size
    window = ui.SettingsWindow()
    button(window.skills, 'Enable').click()
    button(window.skills, 'Uninstall').click()
    window._on_save()
    saved = json.loads(config.read_text())
    assert 'installed_skills' not in saved and saved['opaque'] == 'keep'
    assert source.is_file()


def test_catalogue_cancel_and_save(config):
    window = ui.SettingsWindow()
    window.skills.search.setText('meeting')
    button(window.skills, 'Install').click()
    window.reject()
    assert 'installed_skills' not in json.loads(config.read_text())
    window = ui.SettingsWindow()
    window.skills.search.setText('meeting')
    button(window.skills, 'Install').click()
    window._on_save()
    assert not SkillSession(load_settings()).catalogue_size
    window = ui.SettingsWindow()
    window._widgets['skills_enabled'].setChecked(True)
    window._on_save()
    session = SkillSession(load_settings())
    hit, = session.search('meeting')
    assert 'meeting' in session.read(hit['id'])['instructions']
    with pytest.raises(ValueError):
        session.read(hit['id'], 'private.txt')


def test_malformed_and_missing_packages_are_inert(config):
    source = package(config.parent)
    config.write_text(json.dumps({'skills_enabled': True, 'installed_skills': {
        str(source.parent): 'false', 'bundled:../other': True, 'relative': True,
        str(config.parent / 'gone'): True}}))
    assert not SkillSession(load_settings()).catalogue_size
    window = ui.SettingsWindow()
    window.skills.search.setText('gone')
    button(window.skills, 'Uninstall').click()
    window._on_save()
    assert 'gone' not in config.read_text()


def test_save_cannot_turn_a_string_into_permission(config):
    config.write_text(json.dumps({'skills_enabled': 'false'}))
    ui.SettingsWindow()._on_save()
    assert load_settings().skills_enabled is False


def test_invalid_install_and_duplicate_library_grant(config, monkeypatch):
    source = package(config.parent)
    bad = package(config.parent, 'bad')
    bad.write_text('---\nname: mismatch\ndescription: Test\n---\n')
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *a: None)
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **kw: (str(bad), ''))
    window = ui.SettingsWindow()
    button(window.skills, 'Install SKILL.md').click()
    window._on_save()
    assert 'installed_skills' not in json.loads(config.read_text())
    config.write_text(json.dumps({'skills_enabled': True, 'skills_paths': [str(config.parent)],
                                  'installed_skills': {str(source.parent): True}}))
    assert SkillSession(load_settings()).catalogue_size == 1
