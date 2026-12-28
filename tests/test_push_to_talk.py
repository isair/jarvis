"""Tests for central STT ownership and the push-to-talk key client."""

import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

from desktop_app.ai_core_widget import CORE_THEMES, CORE_THEME_CHOICES
from desktop_app.core_previews import preview_path
from desktop_app.push_to_talk import PTTState, PushToTalkController, format_pynput_key


class FakeKey:
    def __init__(self, name="ctrl_r"):
        self.name = name
        self.char = None


class FakeCharKey:
    def __init__(self, char="a"):
        self.char = char
        self.name = None


def test_ten_core_themes_are_distinct_and_previews_exist():
    assert len(CORE_THEMES) == 10
    assert len(CORE_THEME_CHOICES) == 10
    for name in CORE_THEMES:
        assert os.path.exists(preview_path(name)), f"missing preview for {name}"


def test_format_pynput_key():
    assert format_pynput_key("Key.ctrl_r") == "Ctrl R"
    assert format_pynput_key("char: ") == "' '"


def _sender(commands):
    def send(command, request_id=None):
        commands.append(command)
        return True
    return send


def test_ptt_key_client_sends_press_and_release(qapp):
    commands = []
    controller = PushToTalkController(send_command=_sender(commands))
    controller.configure("Key_Control")
    controller._on_press(FakeKey("ctrl_r"))
    assert controller.state == PTTState.KEY_HOLD_PENDING
    assert commands == ["press"]
    controller._on_release(FakeKey("ctrl_r"))
    assert commands == ["press", "release"]
    assert controller.state == PTTState.IDLE


def test_ptt_key_client_ignores_key_repeat(qapp):
    commands = []
    controller = PushToTalkController(send_command=_sender(commands))
    controller.configure("Key.ctrl_r")
    controller._on_press(FakeKey("ctrl_r"))
    controller._on_press(FakeKey("ctrl_r"))  # OS repeat
    assert commands == ["press"]


def test_ptt_key_client_ignores_other_keys(qapp):
    commands = []
    controller = PushToTalkController(send_command=_sender(commands))
    controller.configure("Key.space")
    controller._on_press(FakeKey("ctrl_r"))
    assert commands == []
    assert controller.state == PTTState.IDLE


def test_ptt_key_client_applies_daemon_status(qapp):
    controller = PushToTalkController(send_command=lambda _cmd, _rid=None: True)
    controller.apply_status("RECORDING")
    assert controller.state == PTTState.RECORDING
    controller.apply_status("IDLE")
    assert controller.state == PTTState.IDLE


def test_config_core_theme_aliases_and_default(tmp_path, monkeypatch):
    from jarvis.config import load_settings, get_default_config
    defaults = get_default_config()
    for key in ("ui_core_theme", "core_theme", "ai_core_theme", "core_style",
                "energy_core", "reactor_theme", "ai_core_style", "ui_core",
                "ui_core_style", "ui_energy_core", "core", "style"):
        assert defaults[key] == "classic_amber"

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"ui_core_theme": "neon_magenta"}), encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(cfg_path))
    cfg = load_settings()
    assert cfg.ui_core_theme == "neon_magenta"
    assert cfg.core_theme == "neon_magenta"
    assert cfg.ai_core_theme == "neon_magenta"


def test_config_voice_mode_defaults(tmp_path, monkeypatch):
    from jarvis.config import load_settings
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(cfg_path))
    cfg = load_settings()
    assert cfg.voice_control_mode == "wake_word"
    assert cfg.push_to_talk_key == "Key.ctrl"
    assert cfg.push_to_talk_enabled is False


class FakeWhisperModel:
    def __init__(self):
        self.calls = 0

    def transcribe(self, audio, **kwargs):
        self.calls += 1
        return [SimpleNamespace(text="hello "), SimpleNamespace(text="world")], None


class FakeSTTManager:
    def __init__(self):
        self.model = FakeWhisperModel()
        self.transcribe_calls = 0

    def transcribe_ptt(self, audio, cfg=None):
        self.transcribe_calls += 1
        return self.model.transcribe(audio)[0] and "hello world"


def test_manager_reuses_single_whisper_instance():
    from jarvis.listening.stt_manager import STTManager

    STTManager.reset()
    manager = STTManager(SimpleNamespace(stt_engine="whisper"))
    model = FakeWhisperModel()
    manager.register_listener_whisper(model, "faster-whisper", "cpu", None)
    assert manager.transcribe_ptt("audio") == "hello world"
    assert manager.transcribe_ptt("audio2") == "hello world"
    assert model.calls == 2
    assert manager.status()["whisper_loaded"] is True
    assert manager.status()["whisper_owner"] == "listener"
    STTManager.reset()


def test_manager_rejects_second_vosk_instance():
    from jarvis.listening.stt_manager import STTManager

    STTManager.reset()
    manager = STTManager(SimpleNamespace(stt_engine="vosk"))
    first = object()
    second = object()
    manager.register_vosk(first)
    with pytest.raises(RuntimeError):
        manager.register_vosk(second)
    assert manager.get_vosk() is first
    STTManager.reset()


def test_manager_rejects_second_whisper_instance():
    from jarvis.listening.stt_manager import STTManager

    STTManager.reset()
    manager = STTManager(SimpleNamespace(stt_engine="whisper"))
    manager.register_listener_whisper(FakeWhisperModel(), "faster-whisper", "cpu", None)
    with pytest.raises(RuntimeError):
        manager.register_listener_whisper(FakeWhisperModel(), "faster-whisper", "cpu", None)
    STTManager.reset()


def test_ptt_engine_release_during_activation_aborts(qapp):
    from jarvis.listening.ptt_engine import PushToTalkEngine, PTTState

    events = []
    engine = PushToTalkEngine(
        SimpleNamespace(stt_engine="vosk", sample_rate=16000),
        SimpleNamespace(),
        voice_thread=None,
        emit=lambda kind, data: events.append((kind, data)),
    )
    engine.press()
    # No artificial hold: the cue starts on the press itself.
    assert engine.state == PTTState.ACTIVATION_SOUND
    engine.release()
    assert engine.state == PTTState.IDLE
    assert not any(data.get("state") == "RECORDING" for kind, data in events if kind == "status")
    # A late activation confirmation must not start recording after abort.
    engine.confirm("activation")
    assert engine.state == PTTState.IDLE


def test_ptt_engine_hold_then_activation_and_deactivation(qapp, monkeypatch):
    from jarvis.listening.ptt_engine import PushToTalkEngine, PTTState

    engine = PushToTalkEngine(
        SimpleNamespace(stt_engine="vosk", sample_rate=16000),
        SimpleNamespace(transcribe_ptt=lambda audio, cfg=None: "hello"),
        voice_thread=None,
        emit=lambda kind, data: None,
    )
    started = {}
    engine._start_recording = lambda: (
        started.setdefault("called", True),
        engine._set_state(PTTState.RECORDING),
    )[1]
    engine.press()
    # The cue starts immediately; recording waits for the sound confirmation.
    assert engine.state == PTTState.ACTIVATION_SOUND
    assert started.get("called") is None
    engine.confirm("activation")
    assert engine.state == PTTState.RECORDING
    engine.release()
    assert engine.state == PTTState.DEACTIVATION_SOUND
    import numpy as np
    engine._chunks = [np.zeros(2000, dtype=np.float32)]
    import jarvis.daemon as daemon_module
    monkeypatch.setattr(daemon_module, "submit_text_query",
                        lambda text, **kwargs: kwargs.get("on_complete") and kwargs["on_complete"]("reply"))
    engine.confirm("deactivation")
    deadline = time.monotonic() + 2.0
    while engine.state != PTTState.IDLE and time.monotonic() < deadline:
        time.sleep(0.01)
    assert engine.state == PTTState.IDLE


def test_manager_loads_whisper_only_once(monkeypatch):
    import sys
    from types import ModuleType
    import jarvis.listening.listener as listener_module
    import jarvis.listening.model_download as model_download
    from jarvis.listening.stt_manager import STTManager

    class FakeModel:
        instances = 0

        def __init__(self, *args, **kwargs):
            FakeModel.instances += 1

        def transcribe(self, audio, **kwargs):
            return [SimpleNamespace(text="ok")], None

    monkeypatch.setattr(listener_module, "FASTER_WHISPER_AVAILABLE", True)
    monkeypatch.setattr(model_download, "prepare_faster_whisper_model", lambda name: name)
    monkeypatch.setitem(sys.modules, "faster_whisper", ModuleType("faster_whisper"))
    sys.modules["faster_whisper"].WhisperModel = FakeModel

    STTManager.reset()
    # Explicit Whisper normally uses the listener-owned model; simulate the
    # manager-owned loading path to assert it loads exactly one model.
    manager = STTManager(SimpleNamespace(stt_engine="whisper", whisper_model="tiny",
                                         whisper_device="cpu", whisper_compute_type="int8"))
    # None forces the manager-owned loading path (the normal explicit
    # Whisper listener path registers the model instead).
    manager._whisper_owner = None
    manager.get_whisper()
    manager.get_whisper()
    assert FakeModel.instances == 1
    assert manager.status()["whisper_owner"] == "manager"
    STTManager.reset()


def test_ptt_engine_transcribes_with_central_manager_and_submits(qapp, monkeypatch):
    import numpy as np
    from jarvis.listening.ptt_engine import PushToTalkEngine, PTTState

    submitted = []
    paused = []

    class FakeVoice:
        def set_capture_paused(self, reason, paused_flag):
            paused.append((reason, paused_flag))

    class FakeManager:
        def transcribe_ptt(self, audio, cfg=None):
            return "hello jarvis"

    import jarvis.daemon as daemon_module

    def fake_submit(text, **kwargs):
        submitted.append(text)
        if kwargs.get("on_complete"):
            kwargs["on_complete"]("reply")

    monkeypatch.setattr(daemon_module, "submit_text_query", fake_submit)

    engine = PushToTalkEngine(
        SimpleNamespace(stt_engine="vosk", sample_rate=16000),
        FakeManager(),
        voice_thread=FakeVoice(),
        emit=lambda kind, data: None,
    )
    engine._start_recording = lambda: engine._set_state(PTTState.RECORDING)
    engine.press()
    assert engine.state == PTTState.ACTIVATION_SOUND
    engine.confirm("activation")
    assert engine.state == PTTState.RECORDING
    engine._chunks = [np.zeros(2000, dtype=np.float32)]
    engine.release()
    assert engine.state == PTTState.DEACTIVATION_SOUND
    engine.confirm("deactivation")
    deadline = time.monotonic() + 2.0
    while engine.state not in (PTTState.IDLE, PTTState.ERROR) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert submitted == ["hello jarvis"]
    assert engine.state == PTTState.IDLE
    assert ("ptt", True) in paused
    assert ("ptt", False) in paused


def test_key_normalization_qt_and_pynput_agree():
    from PyQt6.QtCore import Qt
    from desktop_app.key_names import qt_key_to_canonical, pynput_key_to_canonical, format_key

    assert qt_key_to_canonical(Qt.Key.Key_Space, " ") == "char: "
    assert qt_key_to_canonical(Qt.Key.Key_A, "a") == "char:a"
    assert qt_key_to_canonical(Qt.Key.Key_A, "A") == "char:A"
    assert qt_key_to_canonical(Qt.Key.Key_Escape) == "Key.escape"
    assert qt_key_to_canonical(Qt.Key.Key_Control) == "Key.ctrl"
    assert pynput_key_to_canonical(FakeKey("ctrl_r")) == "Key.ctrl"
    assert pynput_key_to_canonical(FakeCharKey(" ")) == "char: "
    assert format_key("char: ") == "Space"
    assert format_key("Key.ctrl") == "Ctrl"


def test_sound_player_missing_file_reports_error(monkeypatch):
    from desktop_app.sounds import SoundPlayer
    import desktop_app.sounds as sounds
    player = SoundPlayer()
    monkeypatch.setattr(player, "_qt_multimedia_ok", False)
    monkeypatch.setattr(player, "_play_external", lambda name, path: True)
    assert player.play("ptt_activate") is True

    monkeypatch.setattr(sounds, "sound_path", lambda name: "/nonexistent/ptt_missing.wav")
    assert player.play("missing") is False
    assert player.last_error and "not found" in player.last_error


def test_ptt_engine_mode_pauses_and_resumes_vosk(qapp):
    from jarvis.listening.ptt_engine import PushToTalkEngine, PTTState

    paused = []

    class Voice:
        def set_capture_paused(self, reason, value):
            paused.append((reason, value))

    engine = PushToTalkEngine(
        SimpleNamespace(voice_control_mode="wake_word", sample_rate=16000),
        SimpleNamespace(),
        voice_thread=Voice(),
        emit=lambda kind, data: None,
    )
    engine.set_mode("push_to_talk")
    assert engine.state == PTTState.IDLE
    assert ("mode_ptt", True) in paused
    assert ("ptt", True) in paused
    engine.set_mode("wake_word")
    assert ("mode_ptt", False) in paused
    assert ("ptt", False) in paused


def test_settings_key_capture_accepts_qt_key_and_escape(qapp):
    from PyQt6.QtCore import QEvent, Qt
    from PyQt6.QtGui import QKeyEvent
    from desktop_app.settings_window import SettingsWindow

    tray = SettingsWindow.__new__(SettingsWindow)
    tray._key_capture_active = True
    finished = []
    tray._key_capture_finish = lambda canonical=None, cancelled=False: finished.append(
        cancelled and "cancel" or canonical
    )
    tray.eventFilter(None, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_A, Qt.KeyboardModifier.NoModifier, "a"))
    assert finished == ["char:a"]

    tray._key_capture_active = True
    tray.eventFilter(None, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier, ""))
    assert finished[-1] == "cancel"


def test_config_accepts_ptt_alias(tmp_path, monkeypatch):
    from jarvis.config import load_settings
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"voice_control_mode": "ptt"}), encoding="utf-8")
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(cfg_path))
    cfg = load_settings()
    assert cfg.voice_control_mode == "push_to_talk"


def test_ptt_engine_accepts_ptt_alias_and_pauses_vosk(qapp):
    from jarvis.listening.ptt_engine import PushToTalkEngine, PTTState

    paused = []
    calls = []

    class Voice:
        def set_capture_paused(self, reason, value):
            paused.append((reason, value))

        def set_speech_mode(self, mode):
            calls.append(mode)

    engine = PushToTalkEngine(
        SimpleNamespace(voice_control_mode="ptt", sample_rate=16000),
        SimpleNamespace(),
        voice_thread=Voice(),
        emit=lambda kind, data: None,
    )
    assert engine.mode == "push_to_talk"
    engine.set_mode("ptt")
    assert engine.mode == "push_to_talk"
    assert calls == ["push_to_talk"]
    assert ("mode_ptt", True) in paused
    assert ("ptt", True) in paused


def test_listener_set_speech_mode_toggles_pause_and_wake_event(qapp):
    from jarvis.listening.listener import VoiceListener

    listener = VoiceListener.__new__(VoiceListener)
    paused = []
    listener._capture_pause_reasons = frozenset()
    listener._speech_mode = "wake_word"
    listener._wake_mode_event = __import__("threading").Event()
    listener._wake_mode_event.set()
    listener.set_capture_paused = lambda reason, value: paused.append((reason, value))

    listener.set_speech_mode("ptt")
    assert listener._speech_mode == "push_to_talk"
    assert ("mode_ptt", True) in paused
    assert listener._wake_mode_event.is_set() is False

    listener.set_speech_mode("wake_word")
    assert listener._speech_mode == "wake_word"
    assert ("mode_ptt", False) in paused
    assert listener._wake_mode_event.is_set() is True


def test_ptt_ack_matches_request_and_timeout_errors(qapp):
    commands = []
    controller = PushToTalkController(send_command=_sender(commands))
    controller.configure("Key.ctrl")
    controller._on_press(FakeKey("ctrl"))
    assert commands == ["press"]
    # Extract the request id used by the controller.
    request_id = controller._awaiting[1]
    controller.apply_ack(request_id, "press")
    assert controller._awaiting is None

    controller._on_release(FakeKey("ctrl"))
    assert commands[-1] == "release"
    release_id = controller._awaiting[1]
    controller._ack_timeout("release", release_id)
    assert controller.state == PTTState.ERROR


def test_ptt_send_failure_reports_daemon_unavailable(qapp):
    errors = []
    controller = PushToTalkController(send_command=lambda _cmd, _rid=None: False)
    controller.error.connect(errors.append)
    controller._on_press(FakeKey("ctrl"))
    assert controller.state == PTTState.ERROR
    assert errors and "unavailable" in errors[0]


def test_daemon_acknowledges_press_and_release_with_id(qapp, monkeypatch, capsys):
    import jarvis.daemon as daemon_module

    calls = []

    class FakeEngine:
        def press(self):
            calls.append("press")

        def release(self):
            calls.append("release")

    monkeypatch.setattr(daemon_module, "_global_ptt_engine", FakeEngine())
    assert daemon_module.handle_ptt_press_stdin_line(
        '__PTT_PRESS__:{"request_id":"abc"}'
    )
    assert calls == ["press"]
    ack = capsys.readouterr().out
    assert '"id": "abc"' in ack and '"action": "press"' in ack and '"ok": true' in ack

    assert daemon_module.handle_ptt_release_stdin_line(
        '__PTT_RELEASE__:{"request_id":"def"}'
    )
    assert calls == ["press", "release"]
    ack2 = capsys.readouterr().out
    assert '"id": "def"' in ack2 and '"action": "release"' in ack2


def test_ptt_duplicate_release_is_ignored(qapp):
    commands = []
    controller = PushToTalkController(send_command=_sender(commands))
    controller.configure("Key.ctrl")
    controller._on_press(FakeKey("ctrl"))
    controller._on_release(FakeKey("ctrl"))
    count = len(commands)
    controller._on_release(FakeKey("ctrl"))
    assert len(commands) == count


def test_ptt_duplicate_release_is_ignored(qapp):
    commands = []
    controller = PushToTalkController(send_command=_sender(commands))
    controller.configure("Key.ctrl")
    controller._on_press(FakeKey("ctrl"))
    controller._on_release(FakeKey("ctrl"))
    count = len(commands)
    controller._on_release(FakeKey("ctrl"))
    assert len(commands) == count


def test_ptt_release_after_press_ack_timeout_recovers(qapp):
    commands = []
    controller = PushToTalkController(send_command=_sender(commands))
    controller.configure("Key.ctrl")
    controller._on_press(FakeKey("ctrl"))
    request_id = controller._awaiting[1]
    controller._ack_timeout("press", request_id)
    assert controller.state == PTTState.ERROR
    assert controller._press_sent is True

    controller._on_release(FakeKey("ctrl"))
    assert commands[-1] == "release"
    assert controller.state == PTTState.IDLE


def test_ptt_press_while_active_is_ignored(qapp):
    commands = []
    controller = PushToTalkController(send_command=_sender(commands))
    controller.configure("Key.ctrl")
    controller._on_press(FakeKey("ctrl"))
    assert commands == ["press"]
    controller.apply_status("RECORDING")
    controller._on_press(FakeKey("ctrl"))
    assert commands == ["press"]
    assert controller.state == PTTState.RECORDING


def test_configured_numeric_qt_key_normalizes_ctrl(qapp):
    from desktop_app.key_names import normalize_configured_key

    assert normalize_configured_key("Key.16777249") == "Key.ctrl"
    assert normalize_configured_key("Key_Control") == "Key.ctrl"
    # Unknown numeric values are preserved instead of being guessed as Ctrl.
    assert normalize_configured_key("Key.16781571") == "Key.16781571"

    commands = []
    controller = PushToTalkController(send_command=_sender(commands))
    controller.configure("Key.16777249")
    controller._on_press(FakeKey("ctrl"))
    assert commands == ["press"]


def test_wayland_global_capture_falls_back_to_focus(qapp, monkeypatch):
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.delenv("DISPLAY", raising=False)
    controller = PushToTalkController(global_capture=True)
    assert controller._global_capture_available() is False
    controller.start()
    assert controller._focus_filter_installed is True
    assert controller._listener is None


def test_daemon_creates_and_reuses_single_ptt_engine(qapp, monkeypatch):
    import jarvis.daemon as daemon_module

    monkeypatch.setattr(daemon_module, "_global_stt_manager", daemon_module.STTManager(SimpleNamespace(
        voice_control_mode="wake_word", sample_rate=16000,
    )))
    monkeypatch.setattr(daemon_module, "_global_cfg", SimpleNamespace(
        voice_control_mode="wake_word", sample_rate=16000,
    ))
    monkeypatch.setattr(daemon_module, "_global_ptt_engine", None)
    daemon_module._create_ptt_engine(None)
    engine = daemon_module._global_ptt_engine
    assert engine is not None
    daemon_module._create_ptt_engine(None)
    assert daemon_module._global_ptt_engine is engine


def test_daemon_missing_engine_ack_is_false(qapp, monkeypatch, capsys):
    import jarvis.daemon as daemon_module
    monkeypatch.setattr(daemon_module, "_global_stt_manager", None)
    monkeypatch.setattr(daemon_module, "_global_ptt_engine", None)
    assert daemon_module.handle_ptt_press_stdin_line(
        '__PTT_PRESS__:{"request_id":"missing"}'
    )
    out = capsys.readouterr().out
    assert '"ok": false' in out and "no PTT engine" in out


def test_daemon_engine_init_failure_is_visible(qapp, monkeypatch):
    import jarvis.daemon as daemon_module

    monkeypatch.setattr(daemon_module, "_global_stt_manager", daemon_module.STTManager(SimpleNamespace(
        voice_control_mode="wake_word", sample_rate=16000,
    )))
    monkeypatch.setattr(daemon_module, "_global_cfg", SimpleNamespace(
        voice_control_mode="wake_word", sample_rate=16000,
    ))
    monkeypatch.setattr(daemon_module, "_global_ptt_engine", None)

    def boom(*args, **kwargs):
        raise RuntimeError("engine init failed")

    monkeypatch.setattr(daemon_module, "PushToTalkEngine", boom)
    daemon_module._create_ptt_engine(object())
    assert daemon_module._global_ptt_engine is None


def test_dashboard_shows_no_engine_when_missing(qapp, monkeypatch):
    from desktop_app.app import JarvisSystemTray

    class Label:
        text = ""
        def setText(self, value):
            self.text = value

    class Dash:
        def __init__(self):
            self.ptt_label = Label()

    tray = JarvisSystemTray.__new__(JarvisSystemTray)
    tray.is_bundled = True
    tray.dashboard_window = Dash()

    class Manager:
        @staticmethod
        def status():
            return {"vosk_connected": False, "whisper_loaded": False,
                    "active_engine": "vosk"}

    import jarvis.daemon as daemon_module
    monkeypatch.setattr(daemon_module, "_global_stt_manager", Manager())
    monkeypatch.setattr(daemon_module, "_global_ptt_engine", None)
    monkeypatch.setattr(daemon_module, "_last_ptt_init_error", RuntimeError("boom"))
    tray._refresh_stt_status()
    assert tray.dashboard_window.ptt_label.text == "PTT: ERROR"

    monkeypatch.setattr(daemon_module, "_last_ptt_init_error", None)
    tray._refresh_stt_status()
    assert tray.dashboard_window.ptt_label.text == "PTT: INITIALIZING"


def test_concurrent_ptt_init_creates_one_engine(qapp, monkeypatch):
    import jarvis.daemon as daemon_module
    from concurrent.futures import ThreadPoolExecutor

    calls = []
    created = []

    class FakeEngine:
        def __init__(self, *args, **kwargs):
            calls.append(1)
            import time
            time.sleep(0.05)
            self.args = args

    monkeypatch.setattr(daemon_module, "PushToTalkEngine", FakeEngine)
    monkeypatch.setattr(daemon_module, "_global_stt_manager", daemon_module.STTManager(SimpleNamespace(
        voice_control_mode="wake_word", sample_rate=16000,
    )))
    monkeypatch.setattr(daemon_module, "_global_cfg", SimpleNamespace(
        voice_control_mode="wake_word", sample_rate=16000,
    ))
    monkeypatch.setattr(daemon_module, "_global_ptt_engine", None)

    with ThreadPoolExecutor(max_workers=8) as pool:
        engines = list(pool.map(lambda _: daemon_module._ensure_ptt_engine(), range(8)))

    assert len(calls) == 1
    assert all(e is engines[0] for e in engines)
    assert engines[0] is daemon_module._global_ptt_engine


def test_ptt_engine_waits_for_manager_and_keeps_identity(qapp, monkeypatch):
    import jarvis.daemon as daemon_module

    created = []

    class FakeEngine:
        def __init__(self, cfg, manager, voice, emit=None, tts=None, rgb_callback=None):
            created.append((cfg, manager, voice))

    monkeypatch.setattr(daemon_module, "PushToTalkEngine", FakeEngine)
    monkeypatch.setattr(daemon_module, "_global_ptt_engine", None)
    monkeypatch.setattr(daemon_module, "_global_cfg", SimpleNamespace(
        voice_control_mode="wake_word", sample_rate=16000,
    ))
    monkeypatch.setattr(daemon_module, "_global_cfg", None)
    assert daemon_module._ensure_ptt_engine() is None

    manager = daemon_module.STTManager(SimpleNamespace(
        voice_control_mode="wake_word", sample_rate=16000,
    ))
    monkeypatch.setattr(daemon_module, "_global_cfg", SimpleNamespace(
        voice_control_mode="wake_word", sample_rate=16000,
    ))
    monkeypatch.setattr(daemon_module, "_global_stt_manager", manager)
    engine = daemon_module._ensure_ptt_engine()
    assert engine is not None
    assert created[0][1] is manager
    assert daemon_module._ensure_ptt_engine() is engine
    assert len(created) == 1


def test_daemon_recovers_missing_stt_manager_singleton(qapp, monkeypatch):
    import jarvis.daemon as daemon_module

    created = []

    class FakeEngine:
        def __init__(self, cfg, manager, voice, emit=None, tts=None, rgb_callback=None):
            created.append((cfg, manager, voice))

    monkeypatch.setattr(daemon_module, "PushToTalkEngine", FakeEngine)
    manager = daemon_module.STTManager(SimpleNamespace(
        voice_control_mode="wake_word", sample_rate=16000,
    ))
    monkeypatch.setattr(daemon_module.STTManager, "instance", classmethod(
        lambda cls, cfg=None: manager
    ))
    monkeypatch.setattr(daemon_module, "_global_stt_manager", None)
    monkeypatch.setattr(daemon_module, "_global_cfg", SimpleNamespace(
        voice_control_mode="wake_word", sample_rate=16000,
    ))
    monkeypatch.setattr(daemon_module, "_global_ptt_engine", None)

    engine = daemon_module._ensure_ptt_engine()
    assert engine is not None
    assert created[0][1] is manager
    assert daemon_module._global_ptt_engine is engine


def test_daemon_rejects_non_stt_manager(qapp, monkeypatch):
    import jarvis.daemon as daemon_module

    monkeypatch.setattr(daemon_module, "_global_stt_manager", "not a manager")
    monkeypatch.setattr(daemon_module, "_global_cfg", SimpleNamespace(
        voice_control_mode="wake_word", sample_rate=16000,
    ))
    monkeypatch.setattr(daemon_module, "_global_ptt_engine", None)
    daemon_module._create_ptt_engine(object())
    assert daemon_module._global_ptt_engine is None


def test_ptt_engine_duplicate_press_and_confirm_are_ignored(qapp):
    from jarvis.listening.ptt_engine import PushToTalkEngine, PTTState

    starts = []
    engine = PushToTalkEngine(
        SimpleNamespace(stt_engine="vosk", sample_rate=16000),
        SimpleNamespace(transcribe_ptt=lambda audio, cfg=None: "hello"),
        voice_thread=None,
        emit=lambda kind, data: None,
    )
    engine._start_recording = lambda: (starts.append(1),
                                     engine._set_state(PTTState.RECORDING))[1]

    engine.press()
    engine.press()  # duplicate key-down must not restart the cue
    assert engine.state == PTTState.ACTIVATION_SOUND
    engine.confirm("activation")
    engine.confirm("activation")  # duplicate confirmation must not double-record
    assert len(starts) == 1
    assert engine.state == PTTState.RECORDING


def test_ptt_engine_waits_for_tts_playback_before_idle(qapp, monkeypatch):
    import numpy as np
    import jarvis.daemon as daemon_module
    from jarvis.listening.ptt_engine import PushToTalkEngine, PTTState

    class FakeTTS:
        enabled = True

    class FakeManager:
        def transcribe_ptt(self, audio, cfg=None):
            return "hello jarvis"

    submitted = {}

    def fake_submit(text, **kwargs):
        submitted.update(kwargs)
        kwargs["on_speech_started"]()
        kwargs["on_complete"]("spoken answer")

        def finish_playback():
            kwargs["on_speech_finished"]("completed")

        threading.Timer(0.05, finish_playback).start()

    monkeypatch.setattr(daemon_module, "submit_text_query", fake_submit)
    engine = PushToTalkEngine(
        SimpleNamespace(stt_engine="vosk", sample_rate=16000),
        FakeManager(),
        voice_thread=None,
        emit=lambda kind, data: None,
        tts=FakeTTS(),
    )
    engine._start_recording = lambda: engine._set_state(PTTState.RECORDING)

    engine.press()
    engine.confirm("activation")
    engine._chunks = [np.zeros(2000, dtype=np.float32)]
    engine.release()
    engine.confirm("deactivation")

    deadline = time.monotonic() + 2.0
    while engine.state != PTTState.SPEAKING and time.monotonic() < deadline:
        time.sleep(0.01)
    # on_complete fires while playback is still running; IDLE must wait.
    assert engine.state == PTTState.SPEAKING

    deadline = time.monotonic() + 2.0
    while engine.state != PTTState.IDLE and time.monotonic() < deadline:
        time.sleep(0.01)
    assert engine.state == PTTState.IDLE
    assert "on_speech_finished" in submitted


def test_ptt_engine_reply_completes_immediately_without_tts(qapp, monkeypatch):
    import numpy as np
    import jarvis.daemon as daemon_module
    from jarvis.listening.ptt_engine import PushToTalkEngine, PTTState

    class FakeManager:
        def transcribe_ptt(self, audio, cfg=None):
            return "hello jarvis"

    def fake_submit(text, **kwargs):
        kwargs["on_complete"]("answer")

    monkeypatch.setattr(daemon_module, "submit_text_query", fake_submit)
    engine = PushToTalkEngine(
        SimpleNamespace(stt_engine="vosk", sample_rate=16000),
        FakeManager(),
        voice_thread=None,
        emit=lambda kind, data: None,
    )
    engine._start_recording = lambda: engine._set_state(PTTState.RECORDING)

    engine.press()
    engine.confirm("activation")
    engine._chunks = [np.zeros(2000, dtype=np.float32)]
    engine.release()
    engine.confirm("deactivation")

    deadline = time.monotonic() + 2.0
    while engine.state != PTTState.IDLE and time.monotonic() < deadline:
        time.sleep(0.01)
    assert engine.state == PTTState.IDLE


def test_ptt_engine_activation_watchdog_aborts(qapp):
    from jarvis.listening.ptt_engine import PushToTalkEngine, PTTState

    engine = PushToTalkEngine(
        SimpleNamespace(stt_engine="vosk", sample_rate=16000),
        SimpleNamespace(),
        voice_thread=None,
        emit=lambda kind, data: None,
    )
    engine._ACTIVATION_CONFIRM_TIMEOUT_S = 0.1
    engine.press()
    assert engine.state == PTTState.ACTIVATION_SOUND

    deadline = time.monotonic() + 1.0
    while engine.state != PTTState.IDLE and time.monotonic() < deadline:
        time.sleep(0.01)
    assert engine.state == PTTState.IDLE


def test_submit_text_query_uses_shared_tts_and_speech_callbacks(qapp, monkeypatch):
    import threading

    import jarvis.daemon as daemon_module
    from jarvis.reply import engine as engine_module

    captured = {}
    started = []
    finished = []
    completed = []
    done = threading.Event()

    class FakeTTS:
        enabled = True
        device = "default"

    def fake_run(**kwargs):
        captured.update(kwargs)
        if kwargs.get("on_speech_started") is not None:
            kwargs["on_speech_started"]()
        if kwargs.get("on_speech_finished") is not None:
            kwargs["on_speech_finished"]("completed")
        return "hello there"

    def on_started():
        started.append(True)

    def on_finished(outcome):
        finished.append(outcome)

    monkeypatch.setattr(engine_module, "run_reply_engine", fake_run)
    monkeypatch.setattr(daemon_module, "_global_tts_engine", FakeTTS())
    monkeypatch.setattr(daemon_module, "_global_cfg", SimpleNamespace())
    monkeypatch.setattr(daemon_module, "_global_db", object())
    monkeypatch.setattr(daemon_module, "_global_dialogue_memory", object())

    daemon_module.submit_text_query(
        "hello",
        on_complete=lambda reply: (completed.append(reply), done.set()),
        on_speech_started=on_started,
        on_speech_finished=on_finished,
    )
    assert done.wait(2.0)
    assert captured["tts"] is not None
    assert captured["spoken_output"] is True
    assert captured["on_speech_started"] is on_started
    assert captured["on_speech_finished"] is on_finished
    assert started == [True]
    assert finished == ["completed"]
    assert completed == ["hello there"]


def test_submit_text_query_defaults_drive_rgb_speech_states(qapp, monkeypatch):
    """Without caller speech callbacks the high-level lifecycle drives RGB."""
    import threading

    import jarvis.daemon as daemon_module
    from jarvis.reply import engine as engine_module
    from jarvis.rgb import JarvisRGBState

    states = []
    done = threading.Event()

    class FakeTTS:
        enabled = True
        device = "default"

    class FakeRGBManager:
        def set_state(self, state):
            states.append(state)

    def fake_run(**kwargs):
        kwargs["on_speech_started"]()
        kwargs["on_speech_finished"]("completed")
        return "hello there"

    monkeypatch.setattr(engine_module, "run_reply_engine", fake_run)
    monkeypatch.setattr(daemon_module, "_global_tts_engine", FakeTTS())
    monkeypatch.setattr(daemon_module, "_global_rgb_manager", FakeRGBManager())
    monkeypatch.setattr(daemon_module, "_global_cfg", SimpleNamespace())
    monkeypatch.setattr(daemon_module, "_global_db", object())
    monkeypatch.setattr(daemon_module, "_global_dialogue_memory", object())

    daemon_module.submit_text_query(
        "hello",
        on_complete=lambda reply: done.set(),
    )
    assert done.wait(2.0)
    assert states == [JarvisRGBState.SPEAKING, JarvisRGBState.IDLE]


def test_submit_text_query_without_tts_does_not_speak(qapp, monkeypatch):
    import threading

    import jarvis.daemon as daemon_module
    from jarvis.reply import engine as engine_module

    captured = {}
    done = threading.Event()

    def fake_run(**kwargs):
        captured.update(kwargs)
        return "plain text"

    monkeypatch.setattr(engine_module, "run_reply_engine", fake_run)
    monkeypatch.setattr(daemon_module, "_global_tts_engine", None)
    monkeypatch.setattr(daemon_module, "_global_cfg", SimpleNamespace())
    monkeypatch.setattr(daemon_module, "_global_db", object())
    monkeypatch.setattr(daemon_module, "_global_dialogue_memory", object())

    daemon_module.submit_text_query(
        "hello",
        on_complete=lambda reply: done.set(),
    )
    assert done.wait(2.0)
    assert captured["tts"] is None
    assert captured["spoken_output"] is False


def test_create_ptt_engine_passes_shared_tts(qapp, monkeypatch):
    import jarvis.daemon as daemon_module

    created = {}

    class FakeEngine:
        def __init__(self, cfg, manager, voice, emit=None, tts=None, rgb_callback=None):
            created.update(cfg=cfg, manager=manager, voice=voice, emit=emit, tts=tts)

    manager = daemon_module.STTManager(SimpleNamespace(
        voice_control_mode="wake_word", sample_rate=16000,
    ))
    tts = object()
    monkeypatch.setattr(daemon_module, "PushToTalkEngine", FakeEngine)
    monkeypatch.setattr(daemon_module, "_global_stt_manager", manager)
    monkeypatch.setattr(daemon_module, "_global_cfg", SimpleNamespace())
    monkeypatch.setattr(daemon_module, "_global_ptt_engine", None)
    monkeypatch.setattr(daemon_module, "_global_tts_engine", tts)

    daemon_module._create_ptt_engine(None)
    assert created["manager"] is manager
    assert created["tts"] is tts


def test_ptt_ipc_full_sequence_uses_one_engine(qapp, monkeypatch, capsys):
    import numpy as np

    import jarvis.daemon as daemon_module
    from jarvis.listening.ptt_engine import PushToTalkEngine, PTTState

    class FakeTTS:
        enabled = True

    class FakeManager:
        def transcribe_ptt(self, audio, cfg=None):
            return "hello jarvis"

    engine = PushToTalkEngine(
        SimpleNamespace(voice_control_mode="push_to_talk", sample_rate=16000),
        FakeManager(),
        voice_thread=None,
        emit=lambda kind, data: None,
        tts=FakeTTS(),
    )
    engine._start_recording = lambda: engine._set_state(PTTState.RECORDING)
    monkeypatch.setattr(daemon_module, "_global_ptt_engine", engine)
    submitted = {}
    submits = []

    def fake_submit(text, **kwargs):
        submits.append(text)
        submitted.update(kwargs)

    monkeypatch.setattr(daemon_module, "submit_text_query", fake_submit)

    assert daemon_module.handle_ptt_press_stdin_line(
        '__PTT_PRESS__:{"request_id":"p1"}'
    )
    ack = capsys.readouterr().out
    assert '"ok": true' in ack and '"id": "p1"' in ack
    assert engine.state == PTTState.ACTIVATION_SOUND

    assert daemon_module.handle_ptt_confirm_stdin_line(
        '__PTT_CONFIRM__:{"phase":"activation","request_id":"c1"}'
    )
    assert engine.state == PTTState.RECORDING

    engine._chunks = [np.zeros(2000, dtype=np.float32)]
    assert daemon_module.handle_ptt_release_stdin_line(
        '__PTT_RELEASE__:{"request_id":"r1"}'
    )
    assert engine.state == PTTState.DEACTIVATION_SOUND

    assert daemon_module.handle_ptt_confirm_stdin_line(
        '__PTT_CONFIRM__:{"phase":"deactivation","request_id":"c2"}'
    )
    deadline = time.monotonic() + 2.0
    while "on_speech_started" not in submitted and time.monotonic() < deadline:
        time.sleep(0.01)
    assert engine.state in (PTTState.TRANSCRIBING, PTTState.PROCESSING)

    submitted["on_speech_started"]()
    assert engine.state == PTTState.SPEAKING
    # PTT stays locked while the answer is spoken; a new press is ignored.
    engine.press()
    assert engine.state == PTTState.SPEAKING
    assert len(submits) == 1
    submitted["on_complete"]("answer")
    # Generation is done, but playback has not finished; stay SPEAKING.
    assert engine.state == PTTState.SPEAKING
    submitted["on_speech_finished"]("completed")
    assert engine.state == PTTState.IDLE


def test_daemon_ack_is_emitted_before_engine_processing(qapp, monkeypatch):
    import builtins

    import jarvis.daemon as daemon_module

    events = []

    class Engine:
        def press(self):
            events.append("engine.press")

        def release(self):
            events.append("engine.release")

    monkeypatch.setattr(daemon_module, "_global_ptt_engine", Engine())
    real_print = builtins.print

    def spy_print(*args, **kwargs):
        if args:
            events.append(str(args[0]))
        return real_print(*args, **kwargs)

    monkeypatch.setattr(builtins, "print", spy_print)

    assert daemon_module.handle_ptt_press_stdin_line(
        '__PTT_PRESS__:{"request_id":"p1"}'
    )
    ack_index = next(i for i, event in enumerate(events)
                    if event.startswith("__PTT_ACK__"))
    press_index = events.index("engine.press")
    assert ack_index < press_index
