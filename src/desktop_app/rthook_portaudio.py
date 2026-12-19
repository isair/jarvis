"""Make the bundled PortAudio library discoverable in frozen Linux builds."""

from ctypes import util
import os
from pathlib import Path
import sys


def _install_bundled_portaudio_lookup() -> None:
    if not sys.platform.startswith('linux') or not getattr(sys, 'frozen', False):
        return

    bundle_dir = getattr(sys, '_MEIPASS', None)
    if bundle_dir is None:
        return
    portaudio = Path(bundle_dir) / 'libportaudio.so.2'
    alsa_config = Path(os.environ.get('ALSA_CONFIG_PATH') or '/usr/share/alsa/alsa.conf')
    # PortAudio can abort during initialisation if ALSA configuration is missing.
    if not portaudio.is_file() or not alsa_config.is_file():
        return

    find_system_library = util.find_library

    def find_library(name):
        system_library = find_system_library(name)
        if name == 'portaudio' and system_library is None:
            from jarvis.debug import debug_log

            debug_log('Using bundled PortAudio library', 'audio')
            return str(portaudio)
        return system_library

    util.find_library = find_library


_install_bundled_portaudio_lookup()
