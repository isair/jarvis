"""Verify the Linux packaging gate using ELF version-info responses."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parent.parent
CHECKER = ROOT / 'installer' / 'check_linux_glibc.py'
pytestmark = pytest.mark.skipif(os.name != 'posix', reason='The Linux readelf fixture uses a POSIX shell')


@pytest.fixture
def run_abi_check(tmp_path):
    bundle = tmp_path / 'Jarvis'
    bundle.mkdir()
    tools = tmp_path / 'tools'
    tools.mkdir()
    readelf = tools / 'readelf'
    readelf.write_text('#!/bin/sh\ncat "$3.version-info"\n')
    readelf.chmod(0o755)

    def run(version_needs=None):
        (bundle / 'settings.json').write_text('{}')
        if version_needs:
            library = bundle / 'libsample.so'
            library.write_bytes(b'\x7fELF fixture')
            library.with_suffix('.so.version-info').write_text(
                "Version definition section '.gnu.version_d' contains 1 entry:\n"
                '  0x0000: Rev: 1  Flags: none  Index: 1  Cnt: 1  Name: GLIBC_99.0\n\n'
                "Version needs section '.gnu.version_r' contains 1 entry:\n"
                '  000000: Version: 1  File: libc.so.6  Cnt: 1\n'
                f'  0x0010:   Name: GLIBC_{version_needs}  Flags: none  Version: 2\n'
            )
        return subprocess.run(
            [sys.executable, str(CHECKER), str(bundle), '2.9'],
            env={**os.environ, 'PATH': str(tools) + os.pathsep + os.environ['PATH']},
            text=True,
            capture_output=True,
            timeout=10,
        )

    return run


@pytest.mark.unit
def test_older_dependency_passes_regardless_of_exported_versions(run_abi_check):
    result = run_abi_check('2.8.1')
    assert result.returncode == 0, result.stderr
    assert '1 ELF' in result.stdout


@pytest.mark.unit
def test_newer_dependency_blocks_the_release_with_the_offending_library(run_abi_check):
    result = run_abi_check('2.11')
    assert result.returncode == 1
    assert 'libsample.so' in result.stderr
    assert 'GLIBC_2.11' in result.stderr


@pytest.mark.unit
def test_missing_elf_artifact_cannot_pass_the_release_gate(run_abi_check):
    result = run_abi_check()
    assert result.returncode == 1
    assert 'No ELF files' in result.stderr
