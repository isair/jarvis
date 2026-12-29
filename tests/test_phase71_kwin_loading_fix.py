"""Phase 71 loading fix: native plugin install path and uninstall tests.

The install/uninstall scripts are exercised with fake cmake/kwriteconfig6/readelf/nm
tools so the test is fast and independent of the container's KWin toolchain.
The tests assert the actual KWin plugin search path (kwin/effects/plugins),
removal of the old KPackage/script registration, the enable key, and clean
uninstall without duplicates. They also cover multiple build artifacts and
wrong candidates.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
INSTALL = REPO / "kwin" / "jarvis_reactor" / "install.sh"
UNINSTALL = REPO / "kwin" / "jarvis_reactor" / "uninstall.sh"


class FakeTools:
    def __init__(self, root: Path):
        self.bin = root / "bin"
        self.bin.mkdir()
        self.data = root / "data"
        self.data.mkdir()
        self.log = root / "kwriteconfig.log"
        self.plugin_so = root / "plugin.so"
        self.plugin_so.write_text("fake jarvis native plugin\n")

        cmake = self.bin / "cmake"
        cmake.write_text(
            "#!/usr/bin/env bash\n"
            'if [ "${1:-}" = "--build" ]; then\n'
            '    mkdir -p "$FAKE_BUILD_DIR/plugins/kwin/effects/plugins"\n'
            '    if [ ! -f "$FAKE_BUILD_DIR/.no_valid" ]; then\n'
            '        cp "$FAKE_SO" "$FAKE_BUILD_DIR/plugins/kwin/effects/plugins/jarvis-reactor.so"\n'
            "    fi\n"
            "    exit 0\n"
            "fi\n"
            "exit 0\n"
        )
        cmake.chmod(cmake.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        kwriteconfig = self.bin / "kwriteconfig6"
        kwriteconfig.write_text(
            "#!/usr/bin/env bash\n"
            'printf "%s\\n" "$*" >> "$KWCONFIG_LOG"\n'
            "exit 0\n"
        )
        kwriteconfig.chmod(
            kwriteconfig.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        )

        readelf = self.bin / "readelf"
        readelf.write_text(
            "#!/usr/bin/env bash\n"
            'for arg in "$@"; do\n'
            '  case "$arg" in\n'
            "    *jarvis-reactor.so) echo '  [ 1] .note.qt.metadata NOTE'; exit 0 ;;\n"
            "  esac\n"
            "done\n"
            "exit 1\n"
        )
        readelf.chmod(readelf.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        nm = self.bin / "nm"
        nm.write_text(
            "#!/usr/bin/env bash\n"
            'for arg in "$@"; do\n'
            '  case "$arg" in\n'
            "    *jarvis-reactor.so) echo '0000000000005d50 T qt_plugin_query_metadata_v2'; echo '0000000000007990 W _ZNK29jarvis_reactor_effect_factory12createEffectEv'; exit 0 ;;\n"
            "  esac\n"
            "done\n"
            "exit 1\n"
        )
        nm.chmod(nm.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        self.build_dir = root / "build"
        self.env = os.environ.copy()
        self.env.update(
            PATH=f"{self.bin}:{os.environ.get('PATH', '')}",
            XDG_DATA_HOME=str(self.data),
            JARVIS_KWIN_SKIP_METADATA_CHECK="0",
            FAKE_SO=str(self.plugin_so),
            FAKE_BUILD_DIR=str(self.build_dir),
            KWCONFIG_LOG=str(self.log),
        )

    def plugin_dirs(self):
        return [
            self.data / "kwin" / "effects" / "plugins",
            self.data / "qtplugins" / "kwin" / "effects" / "plugins",
        ]

    def make_old_install(self):
        old = self.data / "kwin" / "effects" / "jarvis-reactor"
        old.mkdir(parents=True)
        (old / "metadata.json").write_text('{"KPackageStructure": "KWin/Effect"}')
        for d in self.plugin_dirs():
            d.mkdir(parents=True, exist_ok=True)
            (d / "jarvis-reactor.so").write_text("stale plugin\n")
            (d / "jarvis_reactor_effect.so").write_text("stale legacy plugin\n")
            (d / "metadata.json").write_text("{}")


@pytest.fixture()
def tools(tmp_path):
    return FakeTools(tmp_path)


def run(command, env: dict) -> subprocess.CompletedProcess:
    if isinstance(command, (str, Path)):
        command = [command]
    return subprocess.run(
        [str(part) for part in command],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_install_places_native_plugin_in_kwin_plugin_path_and_removes_kpackage(tools):
    tools.make_old_install()
    result = run([str(INSTALL), str(tools.build_dir)], tools.env)
    assert result.returncode == 0, result.stderr + result.stdout

    primary = tools.data / "kwin" / "effects" / "plugins"
    installed = primary / "jarvis-reactor.so"
    assert installed.is_file(), installed
    assert installed.read_text() == "fake jarvis native plugin\n"
    assert not (primary / "metadata.json").exists()
    assert not (tools.data / "qtplugins" / "kwin" / "effects" / "plugins"
                / "jarvis-reactor.so").exists()

    assert not (tools.data / "kwin" / "effects" / "jarvis-reactor").exists()
    assert not (tools.data / "kwin" / "packages" / "jarvis-reactor").exists()
    for d in tools.plugin_dirs():
        assert not (d / "jarvis_reactor_effect.so").exists()
        assert not (d / "libjarvis_reactor_effect.so").exists()
        assert not (d / "metadata.json").exists()

    log = tools.log.read_text()
    assert "--group Plugins" in log
    assert "--key jarvis-reactorEnabled true" in log


def test_install_uses_first_qt_plugin_path_entry(tools):
    tools.make_old_install()
    root = tools.data / "qtplugins"
    env = dict(tools.env)
    env["QT_PLUGIN_PATH"] = str(root)

    result = run([str(INSTALL), str(tools.build_dir)], env)
    assert result.returncode == 0, result.stderr + result.stdout

    installed = root / "kwin" / "effects" / "plugins" / "jarvis-reactor.so"
    assert installed.is_file(), installed
    assert installed.read_text() == "fake jarvis native plugin\n"
    assert not (tools.data / "kwin" / "effects" / "plugins"
                / "jarvis-reactor.so").exists()


def test_install_system_target_when_requested(tools):
    tools.make_old_install()
    system_dir = tools.data / "system" / "kwin" / "effects" / "plugins"
    env = dict(tools.env)
    env["JARVIS_KWIN_SYSTEM_INSTALL"] = "1"
    env["JARVIS_KWIN_SYSTEM_PLUGIN_DIR"] = str(system_dir)

    result = run([str(INSTALL), str(tools.build_dir)], env)
    assert result.returncode == 0, result.stderr + result.stdout

    installed = system_dir / "jarvis-reactor.so"
    assert installed.is_file(), installed
    assert installed.read_text() == "fake jarvis native plugin\n"
    assert not (tools.data / "kwin" / "effects" / "plugins"
                / "jarvis-reactor.so").exists()


def test_install_is_idempotent(tools):
    tools.make_old_install()
    assert run([str(INSTALL), str(tools.build_dir)], tools.env).returncode == 0
    primary = tools.data / "kwin" / "effects" / "plugins"
    first = (primary / "jarvis-reactor.so").read_bytes()

    result = run([str(INSTALL), str(tools.build_dir)], tools.env)
    assert result.returncode == 0, result.stderr + result.stdout
    assert (primary / "jarvis-reactor.so").read_bytes() == first
    assert len(list(primary.glob("*.so"))) == 1


def test_install_rejects_wrong_legacy_artifact(tools):
    tools.make_old_install()
    wrong = tools.data / "kwin" / "effects" / "plugins" / "jarvis_reactor_effect.so"
    wrong.write_text("legacy plugin\n")
    # Prevent the fake cmake from recreating the valid candidate.
    tools.build_dir.mkdir(parents=True, exist_ok=True)
    (tools.build_dir / ".no_valid").write_text("1")
    result = run([str(INSTALL), str(tools.build_dir)], tools.env)
    assert result.returncode != 0
    assert "no jarvis-reactor.so found" in result.stderr + result.stdout


def test_install_rejects_multiple_valid_artifacts(tools):
    tools.make_old_install()
    second = tools.build_dir / "other" / "plugins" / "kwin" / "effects" / "plugins" / "jarvis-reactor.so"
    second.parent.mkdir(parents=True, exist_ok=True)
    second.write_text("fake jarvis native plugin\n")
    result = run([str(INSTALL), str(tools.build_dir)], tools.env)
    assert result.returncode != 0
    assert "multiple loadable jarvis-reactor.so" in result.stderr + result.stdout


def test_install_selects_correct_artifact_among_stale_files(tools):
    tools.make_old_install()
    stale = tools.build_dir / "lib" / "kwin" / "effects" / "plugins" / "jarvis_reactor_effect.so"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("stale legacy plugin\n")
    result = run([str(INSTALL), str(tools.build_dir)], tools.env)
    assert result.returncode == 0, result.stderr + result.stdout
    primary = tools.data / "kwin" / "effects" / "plugins" / "jarvis-reactor.so"
    assert primary.read_text() == "fake jarvis native plugin\n"


def test_uninstall_removes_plugin_and_disables_effect(tools):
    tools.make_old_install()
    assert run([str(INSTALL), str(tools.build_dir)], tools.env).returncode == 0

    result = run([str(UNINSTALL)], tools.env)
    assert result.returncode == 0, result.stderr + result.stdout

    for d in tools.plugin_dirs():
        assert not (d / "jarvis-reactor.so").exists()
        assert not (d / "jarvis_reactor_effect.so").exists()
        assert not (d / "libjarvis_reactor_effect.so").exists()
        assert not (d / "metadata.json").exists()
    assert not (tools.data / "kwin" / "effects" / "jarvis-reactor").exists()

    log = tools.log.read_text()
    assert "--key jarvis-reactorEnabled false" in log


def test_uninstall_removes_system_target_when_requested(tools):
    tools.make_old_install()
    system_dir = tools.data / "system" / "kwin" / "effects" / "plugins"
    install_env = dict(tools.env)
    install_env["JARVIS_KWIN_SYSTEM_INSTALL"] = "1"
    install_env["JARVIS_KWIN_SYSTEM_PLUGIN_DIR"] = str(system_dir)
    assert run([str(INSTALL), str(tools.build_dir)], install_env).returncode == 0
    assert (system_dir / "jarvis-reactor.so").is_file()

    uninstall_env = dict(tools.env)
    uninstall_env["JARVIS_KWIN_SYSTEM_INSTALL"] = "1"
    uninstall_env["JARVIS_KWIN_SYSTEM_PLUGIN_DIR"] = str(system_dir)
    result = run([str(UNINSTALL)], uninstall_env)
    assert result.returncode == 0, result.stderr + result.stdout
    assert not (system_dir / "jarvis-reactor.so").exists()
    assert not (tools.data / "kwin" / "effects" / "plugins"
                / "jarvis-reactor.so").exists()
    assert "--key jarvis-reactorEnabled false" in tools.log.read_text()


from desktop_app import voice_hud_effect_backend as backend


def test_kwin_backend_requires_native_plugin_and_enabled_key(tmp_path, monkeypatch):
    root = tmp_path / "qtplugins"
    plugin_dir = root / "kwin" / "effects" / "plugins"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "jarvis-reactor.so").write_bytes(b"fake native plugin\n")
    kwinrc = tmp_path / "kwinrc"
    kwinrc.parent.mkdir(parents=True, exist_ok=True)
    kwinrc.write_text("[Plugins]\njarvis-reactorEnabled=true\n")

    monkeypatch.setattr(backend, "_kwin_plugin_roots", lambda: [root])
    monkeypatch.setenv("KWINRC", str(kwinrc))
    assert backend.kwin_effect_installed_and_enabled() is True


def test_kwin_backend_rejects_old_kpackage_only(tmp_path, monkeypatch):
    data_home = tmp_path / "data"
    old = data_home / "kwin" / "effects" / "jarvis-reactor"
    old.mkdir(parents=True)
    (old / "metadata.json").write_text('{"KPackageStructure":"KWin/Effect"}\n')

    root = tmp_path / "qtplugins"
    kwinrc = tmp_path / "kwinrc"
    kwinrc.parent.mkdir(parents=True, exist_ok=True)
    kwinrc.write_text("[Plugins]\njarvis-reactorEnabled=true\n")

    monkeypatch.setattr(backend, "_kwin_plugin_roots", lambda: [root])
    monkeypatch.setenv("KWINRC", str(kwinrc))
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    assert backend.kwin_effect_installed_and_enabled() is False


def test_kwin_backend_rejects_legacy_bare_key(tmp_path, monkeypatch):
    root = tmp_path / "qtplugins"
    plugin_dir = root / "kwin" / "effects" / "plugins"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "jarvis-reactor.so").write_bytes(b"fake native plugin\n")
    kwinrc = tmp_path / "kwinrc"
    kwinrc.parent.mkdir(parents=True, exist_ok=True)
    kwinrc.write_text("[Plugins]\njarvis-reactor=true\n")

    monkeypatch.setattr(backend, "_kwin_plugin_roots", lambda: [root])
    monkeypatch.setenv("KWINRC", str(kwinrc))
    assert backend.kwin_effect_installed_and_enabled() is False


def test_kwin_backend_requires_plugin_in_qt_plugin_path(tmp_path, monkeypatch):
    data_home = tmp_path / "data"
    plugin_dir = data_home / "kwin" / "effects" / "plugins"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "jarvis-reactor.so").write_bytes(b"fake\n")

    root = tmp_path / "qtplugins"
    kwinrc = tmp_path / "kwinrc"
    kwinrc.parent.mkdir(parents=True, exist_ok=True)
    kwinrc.write_text("[Plugins]\njarvis-reactorEnabled=true\n")

    monkeypatch.setattr(backend, "_kwin_plugin_roots", lambda: [root])
    monkeypatch.setenv("KWINRC", str(kwinrc))
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    assert backend.kwin_effect_installed_and_enabled() is False


def test_cmake_uses_automoc_metadata_and_kwin_plugin_path():
    cmake = (REPO / "kwin" / "jarvis_reactor" / "CMakeLists.txt").read_text()
    assert "KWIN_EFFECT_FACTORY" in cmake
    assert "AUTOMOC" in cmake
    assert "metadata.json" in cmake
    assert 'PREFIX ""' in cmake
    assert 'OUTPUT_NAME "jarvis-reactor"' in cmake
    assert 'INSTALL_NAMESPACE "kwin/effects/plugins"' in cmake
    assert "KDE_INSTALL_PLUGINDIR" in cmake
    assert "qt6/plugins" in cmake

    effect_source = (REPO / "kwin" / "jarvis_reactor" / "jarvis_reactor_effect.cpp").read_text()
    assert 'KWIN_EFFECT_FACTORY(JarvisReactorEffect, "metadata.json")' in effect_source

    metadata = (REPO / "kwin" / "jarvis_reactor" / "metadata.json").read_text()
    assert "KPackageStructure" not in metadata
    assert "X-Plasma-API" not in metadata

    install = (REPO / "kwin" / "jarvis_reactor" / "install.sh").read_text()
    assert "kwin/effects/plugins" in install
    assert "kpackagetool" not in install
    assert "jarvis-reactor" in install
    assert "ENABLED_KEY" in install
    assert "${PLUGIN_ID}Enabled" in install
    uninstall = (REPO / "kwin" / "jarvis_reactor" / "uninstall.sh").read_text()
    assert "ENABLED_KEY" in uninstall
    assert "${PLUGIN_ID}Enabled" in uninstall
    assert "PLUGIN_CANDIDATES" in install
    assert "nm -D -C" in install
    assert "grep -qE 'jarvis_reactor_effect_factory.*createEffect'" in install
