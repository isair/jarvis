"""Config load (STT/LLM/HA TTS), desktop GUI imports, and startup defaults."""

import json

import pytest


def test_config_load_reads_stt_llm_and_home_assistant_settings(tmp_path, monkeypatch):
    from jarvis.config import load_settings

    token_file = tmp_path / "ha_token"
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({
        "_config_version": 3,
        "llm_provider": "openai_compatible",
        "llm_base_url": "http://localhost:1234/v1",
        "embedding_base_url": "http://localhost:1234/v1",
        "whisper_model": "tiny",
        "whisper_backend": "faster-whisper",
        "whisper_device": "cpu",
        "whisper_compute_type": "int8",
        "whisper_cpu_threads": 4,
        "whisper_beam_size": 1,
        "whisper_vad_filter": False,
        "endpoint_silence_ms": 600,
        "tts_engine": "home_assistant",
        "tts_home_assistant_url": "http://192.168.178.105:8123",
        "tts_home_assistant_entity_id": "tts.test_pico",
        "tts_home_assistant_token_file": str(token_file),
    }))
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(cfg_path))

    settings = load_settings()
    assert settings.llm_base_url == "http://localhost:1234/v1"
    assert settings.embedding_base_url == "http://localhost:1234/v1"
    assert settings.whisper_model == "tiny"
    assert settings.whisper_device == "cpu"
    assert settings.whisper_compute_type == "int8"
    assert settings.whisper_cpu_threads == 4
    assert settings.whisper_beam_size == 1
    assert settings.whisper_vad_filter is False
    assert settings.endpoint_silence_ms == 600
    assert settings.tts_engine == "home_assistant"
    assert settings.tts_home_assistant_url == "http://192.168.178.105:8123"
    assert settings.tts_home_assistant_entity_id == "tts.test_pico"
    assert settings.tts_home_assistant_token_file == str(token_file)
    assert settings.stt_engine == "vosk"
    assert settings.vosk_ha_entity == "stt.vosk"
    assert settings.vosk_language == "de"


def test_default_config_has_fast_stt_and_no_cuda_default():
    from jarvis.config import get_default_config

    defaults = get_default_config()
    assert defaults["whisper_model"] == "tiny"
    assert defaults["whisper_backend"] in ("auto", "faster-whisper")  # user config pins faster-whisper
    assert defaults["whisper_compute_type"] == "int8"
    assert defaults["whisper_cpu_threads"] == 0  # auto -> min(4, cpu_count)
    assert defaults["whisper_beam_size"] == 1
    assert defaults["whisper_vad_filter"] is False
    assert defaults["endpoint_silence_ms"] == 800  # user config overrides to 600


def test_desktop_gui_modules_import_offscreen(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    assert app is not None

    from desktop_app import app as desktop_app
    from desktop_app import chat_window, face_widget, settings_window

    assert desktop_app is not None
    assert chat_window is not None
    assert face_widget is not None
    assert settings_window is not None
    # The original face/settings/chat widgets must be present.
    assert hasattr(face_widget, "FaceWidget") or hasattr(face_widget, "JarvisFace")
    assert hasattr(settings_window, "SettingsWindow") or hasattr(settings_window, "SettingsDialog")
    assert hasattr(chat_window, "ChatWindow") or hasattr(chat_window, "ChatUi")