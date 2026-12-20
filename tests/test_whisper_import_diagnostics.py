"""Check recovery guidance through voice startup after a Whisper import failure."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(('failure', 'frozen', 'guidance'), [
    ('missing', False, 'pip install faster-whisper'),
    ('dependency', False, 'native dependencies'),
    ('native', False, 'native dependencies'),
    ('missing', True, 'Report Issue in Logs'),
    ('native', True, 'Report Issue in Logs'),
])
def test_whisper_import_failure_reports_the_right_recovery(tmp_path, failure, frozen, guidance):
    repo = Path(__file__).resolve().parents[1]
    fixtures = repo / 'tests' / 'fixtures'
    scenario = tmp_path / 'scenario.py'
    scenario.write_bytes((fixtures / 'whisper_import_probe.py').read_bytes())
    python_paths = [str(repo / 'src')]
    if inherited_path := os.environ.get('PYTHONPATH'):
        python_paths.append(inherited_path)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8',
               PYTHONPATH=os.pathsep.join(python_paths),
               JARVIS_VOICE_DEBUG='1',
               JARVIS_TEST_WHISPER_IMPORT=failure,
               JARVIS_TEST_WHISPER_FROZEN='1' if frozen else '0')
    result = subprocess.run(
        [sys.executable, str(fixtures / 'worker_probe.py'), str(tmp_path), str(scenario)],
        env=env, capture_output=True, encoding='utf-8', timeout=30,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert guidance in output, output
    if guidance != 'pip install faster-whisper':
        assert 'pip install' not in output
    error_type = 'ImportError' if failure == 'native' else 'ModuleNotFoundError'
    assert f'faster-whisper unavailable: {error_type}' in result.stderr
    assert 'OWNED_IMPORT_PRIVATE_VALUE' not in output
