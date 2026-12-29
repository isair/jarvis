"""Central speech-to-text registry.

Exactly one Vosk instance and one Whisper instance exist for the lifetime of
the daemon. The listener registers the instances it owns; PTT uses the same
registry instead of loading a private model.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Optional

from ..debug import debug_log


class STTUnavailableError(RuntimeError):
    """The configured STT engine could not produce a transcript."""


class STTManager:
    """Process-wide owner/registry for Vosk and Whisper."""

    _instance: Optional["STTManager"] = None

    def __init__(self, cfg):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._vosk: Any = None
        self._vosk_registered = False
        self._whisper_model: Any = None
        self._whisper_backend: Optional[str] = None
        self._whisper_device: Optional[str] = None
        self._mlx_repo: Optional[str] = None
        # Whisper mode is owned by VoiceListener; all other modes let the
        # manager own the single PTT Whisper instance.
        self._whisper_owner: Optional[str] = (
            "listener" if str(getattr(cfg, "stt_engine", "vosk") or "vosk") == "whisper"
            else None
        )
        self._whisper_load_error: Optional[str] = None
        self._vosk_health_cache: Optional[bool] = None
        self._vosk_health_checked_at = 0.0
        self._vosk_health_ttl = 5.0

    @classmethod
    def instance(cls, cfg=None):
        if cls._instance is None:
            if cfg is None:
                raise RuntimeError("STTManager requires a config on first use")
            cls._instance = cls(cfg)
        return cls._instance

    @classmethod
    def reset(cls):
        cls._instance = None

    # -- Vosk ---------------------------------------------------------------

    def register_vosk(self, vosk) -> None:
        with self._lock:
            if self._vosk is not None and self._vosk is not vosk:
                raise RuntimeError("A second Vosk instance was attempted")
            self._vosk = vosk
            self._vosk_registered = True

    def get_vosk(self, cfg=None):
        """Return the single Vosk instance, creating it if the listener has not."""
        with self._lock:
            if self._vosk is None:
                from .vosk_stt import VoskSTT
                self._vosk = VoskSTT(cfg or self.cfg)
                self._vosk_registered = True
                debug_log("STT: created central Vosk instance", "voice")
            return self._vosk

    # -- Whisper ------------------------------------------------------------

    def register_listener_whisper(self, model, backend: str, device: Optional[str],
                                  mlx_repo: Optional[str]) -> None:
        """Register the Whisper instance owned by VoiceListener."""
        with self._lock:
            if self._whisper_model is not None and self._whisper_model is not model:
                raise RuntimeError("A second Whisper model was attempted")
            self._whisper_model = model
            self._whisper_backend = backend
            self._whisper_device = device
            self._mlx_repo = mlx_repo
            self._whisper_owner = "listener"
            self._whisper_load_error = None

    def _load_manager_whisper(self) -> None:
        """Load the single Whisper model for PTT when the listener owns Vosk."""
        from .model_download import prepare_faster_whisper_model
        from .listener import (
            FASTER_WHISPER_AVAILABLE, _whisper_cpu_threads, _WhisperModelMemoryError,
        )

        model_name = str(getattr(self.cfg, "whisper_model", "small") or "small")
        device = str(getattr(self.cfg, "whisper_device", "auto") or "auto")
        compute = str(getattr(self.cfg, "whisper_compute_type", "int8") or "int8")
        if device == "auto":
            try:
                import ctranslate2
                device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
            except Exception:
                device = "cpu"
        if device == "cuda":
            try:
                import ctranslate2
                if not ctranslate2.get_cuda_device_count():
                    device = "cpu"
            except Exception:
                device = "cpu"

        compute_types = [compute]
        if compute == "int8":
            compute_types.extend(["float16", "float32"])
        elif compute == "float16":
            compute_types.append("float32")

        cpu_threads = _whisper_cpu_threads(self.cfg)
        last_error = None
        for try_device in (device, "cpu"):
            for try_compute in compute_types:
                try:
                    path = prepare_faster_whisper_model(model_name)
                    model = FASTER_WHISPER_AVAILABLE and __import__(
                        "faster_whisper", fromlist=["WhisperModel"]
                    ).WhisperModel(
                        path, device=try_device, compute_type=try_compute,
                        cpu_threads=cpu_threads, local_files_only=True,
                    )
                    with self._lock:
                        if self._whisper_model is not None and self._whisper_model is not model:
                            raise RuntimeError("A second Whisper model was attempted")
                        self._whisper_model = model
                        self._whisper_backend = "faster-whisper"
                        self._whisper_device = try_device
                        self._whisper_owner = "manager"
                        self._whisper_load_error = None
                    debug_log(
                        f"STT: loaded central Whisper {model_name} "
                        f"({try_device}/{try_compute})",
                        "voice",
                    )
                    return
                except Exception as exc:
                    last_error = exc
                    debug_log(f"STT: Whisper load attempt failed: {exc}", "voice")
        raise RuntimeError(f"Could not load Whisper: {last_error}")

    def get_whisper(self, cfg=None, timeout: float = 10.0):
        """Return the single Whisper engine, loading it once if needed.

        Explicit Vosk mode never loads or exposes Whisper. Auto mode may use
        Whisper only through the caller-supported fallback.
        """
        cfg = cfg or self.cfg
        engine = str(getattr(cfg, "stt_engine", "vosk") or "vosk").lower()
        if engine != "whisper":
            # Vosk (and the auto mode) is exclusive. Whisper only runs when
            # it was explicitly selected as the STT engine.
            raise RuntimeError(
                "Whisper is disabled; select stt_engine=whisper to use it"
            )
        deadline = time.monotonic() + max(0.1, timeout)
        while True:
            with self._lock:
                if self._whisper_model is not None:
                    return self
                if self._whisper_owner == "listener":
                    owner_wait = deadline
                    should_wait = True
                elif self._whisper_owner == "manager":
                    return self
                else:
                    self._whisper_owner = "loading"
                    should_wait = False
            if not should_wait:
                try:
                    self._load_manager_whisper()
                except Exception as exc:
                    with self._lock:
                        self._whisper_load_error = str(exc)
                    raise
                return self
            if time.monotonic() >= owner_wait:
                raise RuntimeError(
                    "Whisper is owned by the voice listener but has not finished loading"
                )
            time.sleep(0.02)

    def transcribe_ptt(self, audio, cfg=None) -> str:
        """Transcribe PTT audio with the configured engine.

        Explicit Vosk (and the auto mode) use the central Wyoming Vosk
        instance and never fall back to Whisper. Whisper mode uses the single
        Whisper instance. The legacy ``vosk_fallback_to_whisper`` setting is
        intentionally ignored; select whisper explicitly to use Whisper.
        """
        cfg = cfg or self.cfg
        engine = str(getattr(cfg, "stt_engine", "vosk") or "vosk").lower()
        if engine == "whisper":
            return self._transcribe_whisper_ptt(audio, cfg)

        try:
            vosk = self.get_vosk(cfg)
        except Exception as exc:
            raise STTUnavailableError(f"Vosk STT unavailable: {exc}") from exc

        sample_rate = int(getattr(cfg, "sample_rate", 16000))
        try:
            text = vosk.transcribe(audio, sample_rate=sample_rate)
        except Exception as exc:
            raise STTUnavailableError(f"Vosk STT unavailable: {exc}") from exc

        if text is None:
            error = getattr(vosk, "_last_error", None) or "Vosk returned no transcript"
            raise STTUnavailableError(f"Vosk STT unavailable: {error}")
        return text

    def _transcribe_whisper_ptt(self, audio, cfg=None) -> str:
        engine = self.get_whisper(cfg)
        with self._lock:
            backend = self._whisper_backend
            model = self._whisper_model
            mlx_repo = self._mlx_repo
        if backend == "mlx":
            import mlx_whisper
            result = mlx_whisper.transcribe(audio, path_or_hf_repo=mlx_repo, language="de")
            return "".join(seg.get("text", "") for seg in result.get("segments", [])).strip()
        if model is None:
            raise RuntimeError("Whisper is not loaded")
        segments, _info = model.transcribe(
            audio, language="de", beam_size=1,
            condition_on_previous_text=False, without_timestamps=True,
            vad_filter=False,
        )
        return "".join(seg.text for seg in segments).strip()

    def status(self) -> dict:
        with self._lock:
            vosk = self._vosk
            whisper_loaded = self._whisper_model is not None
            active = str(getattr(self.cfg, "stt_engine", "vosk") or "vosk")
            if active not in ("vosk", "whisper", "auto"):
                active = "vosk"
            owner = self._whisper_owner
            load_error = self._whisper_load_error

        # A real transport/protocol health check, cached in VoskSTT. The old
        # "object exists" check advertised Vosk as connected even when the
        # Wyoming server was unreachable.
        vosk_connected = False
        vosk_error = None
        if vosk is not None:
            checker = getattr(vosk, "check_connection", None)
            if callable(checker):
                try:
                    # Keep dashboard polling non-blocking; the PTT worker
                    # uses the full Vosk timeout when transcribing.
                    vosk_connected = bool(checker(timeout=0.5))
                except Exception as exc:
                    vosk_connected = False
                    vosk_error = f"{type(exc).__name__}: {exc}"
                if not vosk_connected:
                    vosk_error = getattr(vosk, "_last_error", None) or vosk_error or "Vosk connection unavailable"
            else:
                # Compatibility for test doubles that do not implement health.
                vosk_connected = True

        # Vosk is exclusive for vosk/auto; only explicit whisper uses Whisper.
        active = "whisper" if active == "whisper" else "vosk"

        return {
            "vosk_connected": vosk_connected,
            "vosk_error": vosk_error,
            "whisper_loaded": whisper_loaded,
            "active_engine": active,
            "whisper_owner": owner,
            "whisper_error": load_error,
        }

    def shutdown(self) -> None:
        """Release model references. Called only on daemon shutdown."""
        with self._lock:
            self._vosk = None
            self._vosk_registered = False
            self._whisper_model = None
            self._whisper_backend = None
            self._whisper_device = None
            self._mlx_repo = None
            self._whisper_owner = None
