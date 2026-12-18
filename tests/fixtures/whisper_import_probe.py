"""Exercise listener startup with a controlled faster-whisper import failure."""
import importlib.abc
import os
import sys
from types import SimpleNamespace


class BrokenWhisperImport(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'mlx_whisper':
            raise ModuleNotFoundError(name=fullname)
        if fullname != 'faster_whisper':
            return None
        failure = os.environ['JARVIS_TEST_WHISPER_IMPORT']
        if failure == 'missing':
            raise ModuleNotFoundError(name=fullname)
        if failure == 'dependency':
            raise ModuleNotFoundError('OWNED_IMPORT_PRIVATE_VALUE', name='av')
        raise ImportError('OWNED_IMPORT_PRIVATE_VALUE')


sys.meta_path.insert(0, BrokenWhisperImport())

from jarvis.listening import listener


class SilentInput:
    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        pass


frozen = os.environ['JARVIS_TEST_WHISPER_FROZEN'] == '1'
listener.sys = SimpleNamespace(platform='win32' if frozen else 'linux', frozen=frozen)
listener.sd = SimpleNamespace(query_devices=lambda: [{'max_input_channels': 1}])
listener.resolve_input_device = lambda *args: {}
listener.open_input_stream = lambda *args, **kwargs: (SilentInput(), 16000, 1)
voice = listener.VoiceListener(
    None, SimpleNamespace(whisper_backend='faster-whisper', voice_device=None),
    None, None,
)
voice._start_llm_warmup = lambda: []
voice.run()
