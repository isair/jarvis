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


@pytest.mark.parametrize("available", [False, True], ids=["native-failure", "initialised"])
def test_shared_outcome_is_available_while_its_diagnostic_is_held(monkeypatch, available):
    reporting, release, observer_entered = (threading.Event() for _ in range(3))
    backend = SimpleNamespace(transcribe=lambda *_a, **_kw: {"text": "owned transcription"})
    attempts = []

    def import_mlx():
        attempts.append("mlx")
        if not available:
            raise ImportError("Owned fixture: no Metal device available")
        return backend

    def report(_message, _category):
        reporting.set()
        assert release.wait(5), "Owned diagnostic was not released"

    def select_runtime_backend():
        observer_entered.set()
        listener = SimpleNamespace(cfg=SimpleNamespace(whisper_backend="auto"))
        return VoiceListener._determine_whisper_backend(listener)

    replace_mlx_import(monkeypatch, import_mlx)
    monkeypatch.setattr(whisper_capabilities, "debug_log", report)
    monkeypatch.setattr("jarvis.listening.listener._is_apple_silicon", lambda: True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        setup = pool.submit(setup_wizard.check_mlx_whisper_installed)
        try:
            assert reporting.wait(3)
            runtime = pool.submit(select_runtime_backend)
            assert observer_entered.wait(3)
            assert runtime.result(timeout=2) == ("mlx" if available else "faster-whisper")
        finally:
            release.set()
        assert setup.result(timeout=3) is available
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
            assert "Quit and reopen the Jarvis desktop app" in page.status_label.text()
            assert "GPU-accelerated" not in page.findChild(setup_wizard.QLabel, "subtitle").text()
    finally:
        page.close()


def test_setup_preserves_explicit_faster_whisper_without_probing_mlx(qapp, monkeypatch):
    monkeypatch.setattr(setup_wizard, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(setup_wizard, "check_ffmpeg_installed", lambda: (True, "owned-ffmpeg"))
    monkeypatch.setenv("JARVIS_WHISPER_BACKEND", "faster-whisper")
    attempts = []

    def import_mlx():
        attempts.append("mlx")
        raise ImportError("Owned fixture: explicit fallback should not need Metal")

    replace_mlx_import(monkeypatch, import_mlx)
    page = setup_wizard.WhisperSetupPage()
    try:
        page.initializePage()
        assert not attempts
        assert page.install_mlx_btn.isHidden()
        assert "faster-whisper" in page.status_label.text()
        assert "Quit and reopen" not in page.status_label.text()
    finally:
        page.close()
