"""Piper must be able to phonemise the first reply in a frozen installer."""
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from jarvis.output.tts import PiperTTS


@pytest.mark.unit
@pytest.mark.parametrize('voice_type, missing, available', [
    ('espeak', 'phontab', False),
    ('lithuanian', 'phondata', False),
    ('espeak', 'empty', False),
    ('espeak', None, True),
    ('text', 'phontab', True),
])
def test_missing_phoneme_data_disables_only_dependent_voices(
    tmp_path, monkeypatch, capsys, voice_type, missing, available,
):
    model = tmp_path / 'voice.onnx'
    model.touch()
    model.with_suffix('.onnx.json').write_text('{}')
    for name in ('phontab', 'phondata', 'phonindex', 'intonations'):
        if name != missing:
            (tmp_path / name).write_bytes(b'data')
    if missing == 'empty':
        (tmp_path / 'phonindex').write_bytes(b'')
    voice = SimpleNamespace(
        config=SimpleNamespace(phoneme_type=voice_type, sample_rate=22050),
        espeak_data_dir=tmp_path,
    )
    module = ModuleType('piper.voice')
    module.PiperVoice = SimpleNamespace(load=lambda *args: voice)
    monkeypatch.setitem(sys.modules, 'piper.voice', module)
    engine = PiperTTS(model_path=str(model))
    try:
        engine.start()
        assert engine.enabled is available
        if not available:
            output = capsys.readouterr()
            assert 'phoneme data' in (output.err + output.out).lower()
    finally:
        engine.stop()


@pytest.mark.integration
def test_frozen_piper_phonemises_without_audio_or_a_voice_model(tmp_path):
    if not find_spec('PyInstaller') or not find_spec('piper'):
        pytest.skip('Requires the desktop packaging dependencies')
    hooks = Path(__file__).resolve().parents[1] / 'installer' / 'hooks'
    probe = tmp_path / 'speak.py'
    probe.write_text(
        'from piper.phonemize_espeak import EspeakPhonemizer\n'
        'assert EspeakPhonemizer().phonemize("en-us", "The weather is clear.")\n'
        'print("PHONEMES_READY")\n'
    )
    build = subprocess.run(
        [sys.executable, '-m', 'PyInstaller', '--hidden-import=piper', '--additional-hooks-dir', str(hooks),
         '--exclude-module', 'torch', '--exclude-module', 'scipy', '--exclude-module', 'onnx',
         '--exclude-module', 'matplotlib', '--exclude-module', 'IPython', str(probe)],
        cwd=tmp_path, capture_output=True, text=True, timeout=300,
    )
    assert build.returncode == 0, build.stderr
    app = tmp_path / 'dist' / 'speak' / ('speak.exe' if os.name == 'nt' else 'speak')
    result = subprocess.run([str(app)], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert 'PHONEMES_READY' in result.stdout
