import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

# Robustly locate repository root (directory containing src/jarvis)
_this_file = Path(__file__).resolve()
ROOT = None
for parent in _this_file.parents:
    if (parent / "src" / "jarvis").exists():
        ROOT = parent
        break
if ROOT is None:
    # Fallback to two levels up
    ROOT = _this_file.parent.parent

SRC = ROOT / "src"
# Repository imports expose test helpers; SRC matches the installed package layout.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# Import Jarvis through its production package name.
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


from jarvis.config import get_default_config


@dataclass
class MockConfig:
    """Minimal config object for unit tests that need a config."""
    # Provider-aware fields. Default to Ollama at localhost so tests
    # that don't care about providers keep the historical behaviour.
    llm_provider: str = "ollama"
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: str = ""
    # ``llm_chat_model`` defaults to empty so tests that pin
    # ``ollama_chat_model = "gpt-oss:20b"`` to exercise the LARGE-model
    # branch get the legacy alias promoted into ``llm_chat_model`` by
    # ``__post_init__`` — same shape ``load_settings()`` produces.
    llm_chat_model: str = ""
    background_tasks_enabled: bool = field(default_factory=lambda: get_default_config()['background_tasks_enabled'])
    skills_enabled: bool = field(default_factory=lambda: get_default_config()['skills_enabled'])
    installed_skills: dict = field(default_factory=dict)
    skills_paths: list = field(default_factory=lambda: get_default_config()['skills_paths'].copy())
    wake_word: str = "jarvis"
    wake_aliases: list = field(default_factory=list)
    whisper_model: str = "small"
    whisper_backend: str = field(default_factory=lambda: get_default_config()["whisper_backend"])
    embedding_provider: str = ""
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "nomic-embed-text"
    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "gemma4:e2b"
    ollama_embed_model: str = "nomic-embed-text"
    db_path: str = ":memory:"
    sqlite_vss_path: Optional[str] = None
    voice_debug: bool = True
    tts_enabled: bool = False
    tts_engine: str = "piper"
    tts_voice: Optional[str] = None
    tts_rate: int = 200
    tts_piper_model_path: Optional[str] = None
    tts_piper_speaker: Optional[int] = None
    tts_piper_length_scale: float = 1.0
    tts_piper_noise_scale: float = 0.667
    tts_piper_noise_w: float = 0.8
    tts_piper_sentence_silence: float = 0.2
    tts_chatterbox_device: str = "cpu"
    tts_chatterbox_audio_prompt: Optional[str] = None
    tts_chatterbox_exaggeration: float = 0.5
    tts_chatterbox_cfg_weight: float = 0.5
    web_search_enabled: bool = True
    brave_search_api_key: str = ""
    wikipedia_fallback_enabled: bool = True
    llm_tools_timeout_sec: float = 8.0
    llm_embedding_timeout_sec: float = 10.0
    llm_chat_timeout_sec: float = 45.0
    agentic_max_turns: int = 8
    tool_selection_strategy: str = "embedding"
    fast_model: str = ""
    memory_enrichment_max_results: int = 5
    memory_enrichment_source: str = "diary"
    location_enabled: bool = False
    location_ip_address: Optional[str] = None
    location_auto_detect: bool = False
    location_cgnat_resolve_public_ip: bool = False
    location_cache_minutes: int = 60
    dialogue_memory_timeout: int = 300
    llm_thinking_enabled: bool = False
    intent_judge_thinking_enabled: bool = False
    dictation_thinking_enabled: bool = False
    stop_commands: list = field(default_factory=lambda: get_default_config()["stop_commands"])
    stop_command_fuzzy_ratio: float = field(default_factory=lambda: get_default_config()["stop_command_fuzzy_ratio"])
    dictation_hotkey: str = "ctrl+alt+space"
    mcps: Dict[str, Any] = field(default_factory=dict)
    use_stdin: bool = True

    def __post_init__(self) -> None:
        # Mirror ``load_settings``: when the provider-aware fields are
        # left empty, promote the legacy ``ollama_*`` aliases. Tests can
        # set either pair and end up with consistent reads on either side.
        if not self.llm_chat_model:
            self.llm_chat_model = self.ollama_chat_model
        if not self.llm_base_url:
            self.llm_base_url = self.ollama_base_url
        if not self.embedding_model:
            self.embedding_model = self.ollama_embed_model


@pytest.fixture(autouse=True)
def _isolate_user_config_path(tmp_path_factory, monkeypatch):
    """Select a temporary configuration for every runtime and desktop reader."""
    sandbox = tmp_path_factory.mktemp("jarvis_config_sandbox")
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(sandbox / "config.json"))


@pytest.fixture
def mock_config(monkeypatch):
    """Provide offline configuration and isolate model-backed reply dependencies."""
    from jarvis.reply import engine
    monkeypatch.setattr(engine, 'resolve_uncovered_request', lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, 'render_english_speech', lambda cfg, text: text)
    return MockConfig()


@pytest.fixture(autouse=True)
def _isolate_dictation_history_path(tmp_path, monkeypatch):
    """Default-history consumers share this test's private storage boundary."""
    from jarvis.dictation import paths

    monkeypatch.setattr(paths, "default_history_path", lambda: tmp_path / "default-history.json")


@pytest.fixture(scope="session")
def runtime_temp_root(tmp_path_factory):
    return tmp_path_factory.mktemp("jarvis_runtime_sandbox")


@pytest.fixture(autouse=True)
def _isolate_runtime_tempfiles(runtime_temp_root, monkeypatch):
    """Keep temporary IPC state separate from a running user's Jarvis instance."""
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", str(runtime_temp_root))
    for variable in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(variable, str(runtime_temp_root))


@pytest.fixture
def desktop_log_home(tmp_path, monkeypatch):
    """Resolve desktop diagnostics inside this test's temporary home."""
    from unittest.mock import MagicMock
    from desktop_app import paths

    owned_path = MagicMock(wraps=Path)
    owned_path.home.return_value = tmp_path
    monkeypatch.setattr(paths, "Path", owned_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))


@pytest.fixture
def db():
    """Provide an in-memory database for unit tests."""
    from jarvis.memory.db import Database
    database = Database(":memory:", sqlite_vss_path=None)
    yield database
    database.close()


@pytest.fixture
def dialogue_memory():
    """Provide a dialogue memory instance for unit tests."""
    from jarvis.memory.conversation import DialogueMemory
    return DialogueMemory(inactivity_timeout=300, max_interactions=20)


@pytest.fixture(scope="session")
def _qapplication():
    """Keep one QApplication alive for the entire test process.

    Qt requires exactly one QApplication per process.  Re-uses an existing
    instance when present so repeated test runs inside a single session
    don't error.  The offscreen platform is set as a default so headless CI
    (no DISPLAY, no xvfb) can construct a real QApplication instead of
    aborting; machines with a real display are unaffected because the
    platform is only set when it is not already configured.
    """
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    yield app


@pytest.fixture
def qapp(_qapplication):
    """Dispose each test's widgets while the shared application is still alive."""
    from PyQt6 import sip
    from PyQt6.QtCore import QCoreApplication, QEvent

    existing = set(_qapplication.topLevelWidgets())
    yield _qapplication
    for widget in _qapplication.topLevelWidgets():
        if widget not in existing and not sip.isdeleted(widget):
            widget.deleteLater()
    # Flush deferred destruction, not unrelated timers or application callbacks.
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture(autouse=True)
def _isolate_daemon_lock(tmp_path, monkeypatch):
    """Daemon entry-point tests must not contend with the user's runtime."""
    monkeypatch.setenv("JARVIS_DAEMON_LOCK", str(tmp_path / "jarvis_daemon.lock"))


@pytest.fixture
def no_network(monkeypatch):
    """Opt-in guard for tests that require every dependency to stay in-process."""
    import socket

    attempts = []

    def blocked(sock, address):
        attempts.append(address)
        raise AssertionError("Offline test attempted a network connection")

    from importlib.util import find_spec

    def blocked_native(*args, **kwargs):
        attempts.append("native HTTP request")
        raise AssertionError("Offline test attempted a native network connection")

    # Minimal dependency jobs cannot load the optional native client.
    if find_spec("curl_cffi") is not None:
        from curl_cffi.requests import Session
        monkeypatch.setattr(Session, "request", blocked_native)
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    yield
    assert not attempts, f"Unmocked network attempts: {attempts}"


@pytest.fixture
def owned_loopback_network(monkeypatch):
    """Permit HTTP and socket connections only to endpoints owned by this test."""
    import ipaddress
    import socket
    from urllib.parse import urlsplit
    import requests

    bound_sockets = []
    denied = []
    real_bind = socket.socket.bind
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_send = requests.Session.send

    def address(host):
        try:
            return ipaddress.ip_address(host)
        except ValueError:
            try:
                return ipaddress.ip_address(socket.getaddrinfo(
                    host, None, flags=socket.AI_NUMERICHOST,
                )[0][4][0])
            except (OSError, TypeError):
                return None

    def is_loopback(host):
        selected = address(host)
        return selected is not None and selected.is_loopback

    def reject():
        denied.append("unowned network operation")
        raise AssertionError("Local provider tests require an owned loopback endpoint")

    def owns(host, port):
        return is_loopback(host) and any(
            stream.fileno() >= 0 and stream.getsockname()[1] == port
            and address(stream.getsockname()[0]) == address(host)
            for stream in bound_sockets
        )

    def bind(stream, address):
        if not isinstance(address, tuple) or not is_loopback(address[0]):
            reject()
        result = real_bind(stream, address)
        bound_sockets.append(stream)
        return result

    def connect(stream, address, *, operation):
        if not isinstance(address, tuple) or not owns(address[0], address[1]):
            reject()
        return operation(stream, address)

    def send(session, request, **kwargs):
        target = urlsplit(request.url)
        if not owns(target.hostname, target.port):
            reject()
        return real_send(session, request, **kwargs)

    monkeypatch.setattr(socket.socket, "bind", bind)
    monkeypatch.setattr(socket.socket, "connect", lambda stream, address: connect(stream, address, operation=real_connect))
    monkeypatch.setattr(socket.socket, "connect_ex", lambda stream, address: connect(stream, address, operation=real_connect_ex))
    monkeypatch.setattr(socket, "getfqdn", lambda name="": "localhost")
    monkeypatch.setattr(requests.Session, "send", send)
    yield
    for stream in bound_sockets:
        stream.close()
    assert not denied, "A local provider test attempted an unowned network operation"


@pytest.fixture
def owned_loopback_http(owned_loopback_network, monkeypatch):
    """Keep owned HTTP tests independent of ambient proxies and credentials."""
    import requests

    real_init = requests.Session.__init__

    def initialise(session, *args, **kwargs):
        real_init(session, *args, **kwargs)
        session.trust_env = False

    monkeypatch.setattr(requests.Session, "__init__", initialise)


@pytest.fixture
def settings_config_path(qapp, tmp_path, monkeypatch):
    """Isolate the settings dialogue from user configuration and audio devices."""
    from desktop_app import settings_window as sw

    path = tmp_path / "config.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(path))
    monkeypatch.setattr(sw, "get_input_devices", lambda: [("", "Default"), ("7", "Microphone")])
    monkeypatch.setattr(sw.QMessageBox, "information", lambda *args: None)
    return path


@pytest.fixture
def silent_thinking_tunes(monkeypatch):
    """Exercise real cue workers against owned output streams and drain them."""
    import sounddevice
    from jarvis.output import tune_player

    players = []
    streams = []
    real_player = tune_player.TunePlayer

    class SilentStream:
        def __init__(self, **kwargs):
            self.closed = False
            streams.append(self)

        def start(self):
            pass

        def close(self):
            self.closed = True

    class OwnedPlayer(real_player):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            players.append(self)

    monkeypatch.setattr(sounddevice, 'OutputStream', SilentStream)
    monkeypatch.setattr(tune_player, 'TunePlayer', OwnedPlayer)
    try:
        yield
    finally:
        workers = [player._thread for player in players if player._thread is not None]
        for player in players:
            player.stop_tune()
        for worker in workers:
            worker.join(timeout=5)
        assert all(not worker.is_alive() for worker in workers), 'Test left a thinking-cue worker running'
        assert all(not player.is_playing() for player in players), 'Test left a thinking cue active'
        assert all(stream.closed for stream in streams), 'Test left an output stream open'


@pytest.fixture
def make_speech_backend(monkeypatch, tmp_path):
    """Run real speech workers against owned synthesis and audio boundaries."""
    import queue
    import sys
    from types import ModuleType, SimpleNamespace
    import numpy as np
    import sounddevice
    from jarvis import activity

    monkeypatch.setattr(activity, '_get_jarvis_state_file', lambda: str(tmp_path / 'owned-speech-state'))
    state = activity.JarvisStateManager()
    state.set_state(activity.JarvisState.IDLE)
    monkeypatch.setattr(activity, '_jarvis_state_instance', state)
    engines = []

    def create(backend):
        engine = backend()
        engines.append(engine)
        monkeypatch.setattr(engine, '_start_if_current', lambda generation: None)

        class DrainingQueue(queue.Queue):
            def get(self, *args, **kwargs):
                try:
                    return super().get(block=False)
                except queue.Empty:
                    engine._stop.set()
                    raise

        engine._q = DrainingQueue()
        sample_rate = 100
        lengths = {'first': sample_rate, 'second': sample_rate * 2, 'cancelled': sample_rate}

        def samples(text):
            if text == 'cancelled':
                engine.interrupt()
            return np.zeros(lengths.get(text, sample_rate), dtype=np.int16)

        class SilentStream:
            active = False

            def __init__(self, **kwargs):
                self.callback = kwargs['callback']

            def start(self):
                self.active = True
                try:
                    while self.active:
                        self.callback(np.zeros((1024, 1), dtype=np.int16), 1024, None, None)
                except (sounddevice.CallbackStop, sounddevice.CallbackAbort):
                    self.active = False

            def abort(self):
                self.active = False

            def close(self):
                self.active = False

        monkeypatch.setattr(sounddevice, 'OutputStream', SilentStream)
        config = ModuleType('piper.config')
        config.SynthesisConfig = lambda **kwargs: kwargs
        monkeypatch.setitem(sys.modules, 'piper.config', config)
        engine._sample_rate = sample_rate
        engine._voice = SimpleNamespace(synthesize=lambda text, cfg: [
            SimpleNamespace(audio_int16_array=samples(text))])
        monkeypatch.setattr(engine, '_ensure_initialized', lambda: True, raising=False)
        engine._model = SimpleNamespace(sr=sample_rate, generate=lambda text, **kwargs: samples(text)[None, :])
        monkeypatch.setattr(engine, '_ensure_model', lambda: True, raising=False)
        audio = ModuleType('torchaudio')
        audio.save = lambda *args, **kwargs: None
        monkeypatch.setitem(sys.modules, 'torchaudio', audio)
        pygame = ModuleType('pygame')
        music = SimpleNamespace(load=lambda path: None, play=lambda: None,
                                stop=lambda: None, get_busy=lambda: False)
        pygame.mixer = SimpleNamespace(init=lambda **kwargs: None, quit=lambda: None, music=music)
        pygame.time = SimpleNamespace(wait=lambda duration: None)
        monkeypatch.setitem(sys.modules, 'pygame', pygame)
        return engine

    yield create
    for engine in engines:
        engine.stop()
        worker = engine._thread
        if worker is not None:
            worker.join(timeout=3)
            assert not worker.is_alive(), 'Owned speech worker did not finish'


@pytest.fixture(autouse=True)
def owned_written_delivery_boundary(monkeypatch, request):
    """Unit engine scenarios own an identity written renderer, never a model service.

    Written-delivery tests restore the production adapter with an owned backend.
    Native evals live outside this test tree and exercise actual rendering.
    """
    if 'mock_config' not in request.fixturenames and 'jarvis.reply.engine' not in sys.modules:
        return
    from jarvis.reply import engine
    from jarvis.reply.timer_delivery import TimerPreparation, TimerRequest
    monkeypatch.setattr(engine, 'render_written_reply', lambda cfg, request, text, cancel_event=None, protect_numbers=False, deadline=None: text)
    monkeypatch.setattr(engine, 'prepare_timer_arguments', lambda cfg, request, args, **kw: TimerPreparation(dict(args), TimerRequest(None)))
    monkeypatch.setattr(engine, 'timer_reply_source', lambda cfg, request, draft, records, deadline, cancel_event=None: draft)
