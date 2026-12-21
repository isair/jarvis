"""Collect the speech resources beside the package that owns PiperVoice."""
from importlib.util import find_spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files


# The public piper import can be an alias for a different package.
package = "piper_tts" if find_spec("piper_tts") else "piper"
datas = collect_data_files(package, includes=[
    'espeak-ng-data/**', 'tashkeel/**', 'hebrew/**', 'lithuanian/**', 'rules/**',
])
if not any(Path(source).name == 'phontab' and Path(source).stat().st_size
           for source, _ in datas):
    raise RuntimeError('❌ Missing Piper phoneme data in the desktop build')
