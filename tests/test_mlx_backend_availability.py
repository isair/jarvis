"""Setup, listening and dictation share optional MLX import outcomes."""

import builtins
from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace

import pytest

from desktop_app import setup_wizard
from jarvis.dictation.dictation_engine import DictationEngine
from jarvis.listening import whisper_capabilities
from jarvis.listening.listener import VoiceListener

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_network")]


@pytest.fixture(autouse=True)
def isolated_backend(monkeypatch):
    monkeypatch.setattr(whisper_capabilities, "_mlx_backend", None, raising=False)
    monkeypatch.setattr(whisper_capabilities, "_mlx_import_failed", False, raising=False)


def replace_mlx_import(monkeypatch, import_mlx):
    original_import = builtins.__import__

    def import_package(name, *args, **kwargs):
        if name == "mlx_whisper":
            return import_mlx()
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_package)


def test_failed_native_import_is_not_repeated_across_consumers(monkeypatch):
    attempts = []

    def no_metal():
        attempts.append("mlx")
        raise ImportError("Owned fixture: no Metal device available")

    replace_mlx_import(monkeypatch, no_metal)
    monkeypatch.setattr("jarvis.listening.listener._is_apple_silicon", lambda: True)
    listener = SimpleNamespace(cfg=SimpleNamespace(whisper_backend="auto"))
    dictation = SimpleNamespace(_mlx_repo_ref=lambda: "owned-snapshot")

    assert not setup_wizard.check_mlx_whisper_installed()
    assert not setup_wizard.check_mlx_whisper_installed()
    assert VoiceListener._determine_whisper_backend(listener) == "faster-whisper"
    assert DictationEngine._transcribe_mlx(dictation, b"owned audio") == ""
    assert attempts == ["mlx"]


def test_newly_installed_package_is_available_to_all_consumers(monkeypatch):
    attempts = []
    backend = SimpleNamespace(transcribe=lambda *args, **kwargs: {"text": "owned transcription"})
    installed = False

    def import_mlx():
        attempts.append("mlx")
        if not installed:
            raise ModuleNotFoundError("No module named 'mlx_whisper'", name="mlx_whisper")
        return backend

    replace_mlx_import(monkeypatch, import_mlx)
    monkeypatch.setattr("jarvis.listening.listener._is_apple_silicon", lambda: True)
    listener = SimpleNamespace(cfg=SimpleNamespace(whisper_backend="auto"))
    dictation = SimpleNamespace(_mlx_repo_ref=lambda: "owned-snapshot")

    assert not setup_wizard.check_mlx_whisper_installed()
    installed = True
    assert setup_wizard.check_mlx_whisper_installed()
    assert VoiceListener._determine_whisper_backend(listener) == "mlx"
    assert DictationEngine._transcribe_mlx(dictation, b"owned audio") == "owned transcription"
    assert attempts == ["mlx", "mlx"]


def test_concurrent_setup_checks_share_one_native_import(monkeypatch):
    entered, resume, second_started = (threading.Event() for _ in range(3))
    attempts = []

    def no_metal():
        attempts.append("mlx")
        entered.set()
        assert resume.wait(3)
        raise ImportError("Owned fixture: no Metal device available")

    def second_check():
        second_started.set()
        return setup_wizard.check_mlx_whisper_installed()

    replace_mlx_import(monkeypatch, no_metal)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(setup_wizard.check_mlx_whisper_installed)
        try:
            assert entered.wait(3)
            second = pool.submit(second_check)
            assert second_started.wait(3)
        finally:
            resume.set()
        assert first.result(timeout=3) is False
        assert second.result(timeout=3) is False
    assert attempts == ["mlx"]


@pytest.mark.parametrize("missing_package", [False, True], ids=["native-failure", "missing-package"])
def test_source_setup_offers_installation_only_for_a_missing_package(qapp, monkeypatch, missing_package):
    monkeypatch.setattr(setup_wizard, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(setup_wizard, "check_ffmpeg_installed", lambda: (True, "owned-ffmpeg"))

    def import_mlx():
        if missing_package:
            raise ModuleNotFoundError("No module named 'mlx_whisper'", name="mlx_whisper")
        raise ImportError("Owned fixture: no Metal device available")

    replace_mlx_import(monkeypatch, import_mlx)
    page = setup_wizard.WhisperSetupPage()
    try:
        page._refresh_mlx_status()
        if missing_package:
            assert not page.install_mlx_btn.isHidden()
            assert page.install_mlx_btn.isEnabled()
            assert "Install MLX Whisper" in page.status_label.text()
        else:
            assert page.install_mlx_btn.isHidden()
            assert "faster-whisper" in page.status_label.text()
            assert "Install MLX Whisper" not in page.status_label.text()
    finally:
        page.close()
