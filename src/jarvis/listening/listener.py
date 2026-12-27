"""
Voice Listener - Main orchestrator for voice capture and processing.

Coordinates audio capture, speech recognition, echo detection, and state management.
"""

from __future__ import annotations
import functools
import re
import unicodedata
import os
import threading
import time
import queue
import sys
import platform
from collections import deque
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING, Any, Callable, Literal
from datetime import datetime

from contextlib import contextmanager

from . import whisper_capabilities
from .echo_detection import EchoDetector
from .model_download import ModelDownloadError
from .state_manager import StateManager, ListeningState
from ..utils.audio_lock import portaudio_lock
from ..utils.audio_capture import mono_capture, open_input_stream, resolve_input_device
from ..utils.audio_diagnostics import InputSignalLevels, input_device_label
from .wake_detection import is_wake_word_detected, is_stop_command, is_stop_command_echo
from .transcript_buffer import TranscriptBuffer
from .vosk_stt import VoskSTT
from .intent_judge import (
    IntentJudge,
    _is_low_power_mode_enabled,
    create_intent_judge,
    warm_up_chat_model,
)
from ..debug import debug_log
from ..llm import get_embedding_backend
from ..utils.location import is_location_available

if TYPE_CHECKING:
    from ..memory.db import Database
    from ..memory.conversation import DialogueMemory
    from ..output.tts import SpeechRequest


@dataclass(frozen=True)
class LowConfidenceEvent:
    """A rejected Whisper segment, available in memory to listener consumers."""

    confidence: float
    transcript: str
    reason: Literal["low_confidence"] = "low_confidence"


def _continues_exchange(heard: str, spoken: str) -> bool:
    """Conservative cues for a hot-window follow-up when inference fails."""
    questions = ("?", "？", "؟")
    if not heard:
        return False
    if heard.endswith(questions) or spoken.rstrip().endswith(questions):
        return True
    if unicodedata.category(heard[-1]).startswith("P"):
        return False

    # ASR can omit punctuation. Require a word in common with playback.
    # Literal echoes are checked separately with combining marks intact.
    def words(text: str) -> set[str]:
        return set(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))

    return bool(words(heard) & words(spoken))


def is_whisper_hallucination(no_speech_prob: float, threshold: float) -> bool:
    """Shared Whisper no-speech gate.

    Whisper can report high `avg_logprob` confidence on hallucinated phrases
    when the audio is silent or noise. `no_speech_prob` is an independent
    signal and must be checked first. Used by both the faster-whisper path
    (`_filter_noisy_segments`) and the MLX path (`_transcribe_audio`) so
    both backends apply identical policy.
    """
    return no_speech_prob >= threshold


@dataclass(frozen=True)
class _CapturedAudio:
    audio: Any
    generation: int
    playback: SpeechRequest | None = None
    sequence: int = 0


@dataclass(frozen=True)
class _TranscriptionJob:
    audio: Any
    start_time: float
    end_time: float
    energy: float
    capture_generation: int
    captured_during_tts: bool
    captured_tts_start_time: float


@dataclass(frozen=True)
class _TranscriptionResult:
    text: str
    language: Optional[str]
    low_confidence_events: tuple[LowConfidenceEvent, ...]
    start_time: float
    end_time: float
    energy: float
    capture_generation: int
    captured_during_tts: bool
    captured_tts_start_time: float

# Audio processing imports (optional)
try:
    import sounddevice as sd
except Exception as e:
    sd = None
    debug_log(f"audio capture import unavailable ({type(e).__name__}): {e}", "voice")
    print(f"  ❌ Audio capture unavailable: {e}", flush=True)
    print("     🔧 Check the application's audio libraries and drivers", flush=True)
    if sys.platform == 'linux':
        print("     🐧 On Linux, ensure PortAudio is installed: sudo apt install libportaudio2", flush=True)

try:
    import numpy as np
except Exception as e:
    np = None
    debug_log(f"audio processing import unavailable ({type(e).__name__}): {e}", "voice")
    print("  ❌ Audio processing unavailable. Reinstall the application's audio dependencies.", flush=True)

try:
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='pkg_resources is deprecated',
                                category=UserWarning, module='webrtcvad')
        import webrtcvad
except Exception as e:
    webrtcvad = None
    debug_log(f"optional VAD import unavailable ({type(e).__name__}): {e}", "voice")
    print("  ⚠️ Advanced speech detection unavailable; using audio-level detection.", flush=True)

# Whisper backend imports - try MLX first on Apple Silicon, fall back to faster-whisper
MLX_WHISPER_AVAILABLE = False
FASTER_WHISPER_AVAILABLE = False

def _is_apple_silicon() -> bool:
    """Check if running on Apple Silicon Mac."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _get_mic_permission_hint() -> str:
    """Return platform-appropriate microphone permission guidance."""
    if sys.platform == 'win32':
        return "Windows Settings > Privacy > Microphone > Allow apps to access"
    elif sys.platform == 'darwin':
        return "System Settings > Privacy & Security > Microphone"
    else:
        return "`pactl list sources` or audio settings for your desktop environment"

def _resample(audio, src_rate: int, dst_rate: int):
    """Resample a 1-D float32 numpy array from *src_rate* to *dst_rate*.

    Uses linear interpolation — fast and good enough for speech going into Whisper.
    """
    if src_rate == dst_rate or np is None:
        return audio
    ratio = dst_rate / src_rate
    n_out = int(len(audio) * ratio)
    indices = np.arange(n_out) / ratio
    return np.interp(indices, np.arange(len(audio)), audio).astype(np.float32)


def _setup_nvidia_dll_path() -> None:
    """Add NVIDIA CUDA DLL directories to PATH on Windows.

    The pip packages nvidia-cublas-cu12 and nvidia-cudnn-cu12 install DLLs
    under site-packages/nvidia/*/bin/ which isn't on PATH by default.
    PyInstaller bundles place them in {app}/cuda/. This function finds
    both locations and prepends them to PATH so ctypes.CDLL can find them.
    """
    import os

    dirs_to_add = []

    # 1. Check for NVIDIA pip packages in site-packages
    try:
        import nvidia.cublas  # type: ignore[import-untyped]
        for pkg_path in nvidia.cublas.__path__:
            bin_dir = os.path.join(pkg_path, "bin")
            if os.path.isdir(bin_dir):
                dirs_to_add.append(bin_dir)
    except (ImportError, AttributeError):
        pass

    try:
        import nvidia.cudnn  # type: ignore[import-untyped]
        for pkg_path in nvidia.cudnn.__path__:
            bin_dir = os.path.join(pkg_path, "bin")
            if os.path.isdir(bin_dir):
                dirs_to_add.append(bin_dir)
    except (ImportError, AttributeError):
        pass

    # 2. Check for CUDA DLLs in app directory (installed by install_cuda.ps1)
    # For frozen apps: check next to the executable (not _MEIPASS, since
    # CUDA libs are downloaded post-install, not bundled in the archive)
    if getattr(sys, "frozen", False):
        app_dir = os.path.dirname(sys.executable)
    else:
        app_dir = None

    if app_dir:
        cuda_dir = os.path.join(app_dir, "cuda")
        if os.path.isdir(cuda_dir):
            dirs_to_add.append(cuda_dir)

    # 3. Register DLL directories (must happen before ctypes.CDLL probes)
    # Use both os.add_dll_directory (for ctypes.CDLL) and PATH (for
    # subprocess/child processes). On Windows, PATH changes after process
    # start don't affect ctypes.CDLL search — add_dll_directory is needed.
    if dirs_to_add:
        current_path = os.environ.get("PATH", "")
        new_entries = os.pathsep.join(dirs_to_add)
        os.environ["PATH"] = new_entries + os.pathsep + current_path
        for d in dirs_to_add:
            try:
                os.add_dll_directory(d)
            except (OSError, AttributeError):
                pass
            debug_log(f"added NVIDIA DLL path: {d}", "voice")


@functools.lru_cache(maxsize=None)
def _probe_cuda_available() -> tuple[bool, list[str]]:
    """Probe cuBLAS + cuDNN availability once per process and cache the result.

    The version ranges intentionally span more than the currently pinned
    versions in `installer/windows/install_cuda.ps1` (`cublas64_12.dll`,
    `cudnn_ops64_9.dll`) so a future installer bump doesn't silently fall
    back to CPU until this probe is updated too. A bump outside the
    existing range still requires widening these ranges — the relationship
    is by convention, not enforced.

    Cached because DLLs don't appear or disappear while the process is
    running, and the scan does up to 18 `LoadLibrary` calls on a miss.
    """
    _setup_nvidia_dll_path()

    missing_libs: list[str] = []
    cublas_found = False
    cudnn_found = False
    try:
        import ctypes

        for ver in range(20, 10, -1):
            try:
                ctypes.CDLL(f"cublas64_{ver}.dll")
                cublas_found = True
                debug_log(f"cuBLAS found (cublas64_{ver}.dll)", "voice")
                break
            except OSError:
                continue
        if not cublas_found:
            missing_libs.append("cuBLAS")

        for ver in range(15, 7, -1):
            try:
                ctypes.CDLL(f"cudnn_ops64_{ver}.dll")
                cudnn_found = True
                debug_log(f"cuDNN found (cudnn_ops64_{ver}.dll)", "voice")
                break
            except OSError:
                continue
        if not cudnn_found:
            missing_libs.append("cuDNN")
    except Exception as e:
        debug_log(f"CUDA library probe failed: {e}", "voice")

    return cublas_found and cudnn_found, missing_libs


def _probe_windows_cuda_libraries(device: str) -> tuple[str, list[str]]:
    """Return the device to use and any missing CUDA lib names.

    Short-circuits on non-Windows or non-CUDA device strings. Otherwise
    delegates to the cached `_probe_cuda_available()` so the expensive DLL
    scan only runs once per process lifetime.
    """
    if sys.platform != "win32" or device not in ("auto", "cuda"):
        return device, []

    available, missing_libs = _probe_cuda_available()
    if not available:
        return "cpu", missing_libs
    return device, []


def _print_cuda_unavailable_hint(missing_libs: list[str]) -> None:
    """Print the user-facing CUDA-missing message and recovery hint.

    The hint deliberately points at the tray action, not at "reinstall the
    app". The Inno Setup task only fires once and skips on stale marker
    files, so reinstalling without first deleting `{app}\\cuda` rarely
    fixes the underlying problem. The tray action re-runs install_cuda.ps1
    directly with UAC, which is the actual recovery path.
    """
    debug_log(f"CUDA libraries missing: {missing_libs}, forcing CPU mode", "voice")
    print("  ℹ️  CUDA not available, using CPU mode", flush=True)
    if missing_libs:
        print(f"     Missing: {', '.join(missing_libs)}", flush=True)
    print(
        "  💡 For GPU acceleration, click 'Reinstall GPU libraries' in the Jarvis tray menu",
        flush=True,
    )


try:
    if _is_apple_silicon():
        import mlx_whisper
        MLX_WHISPER_AVAILABLE = True
        debug_log("mlx-whisper loaded successfully", "voice")
except Exception as _mlx_err:
    mlx_whisper = None
    if _is_apple_silicon():
        debug_log(f"mlx-whisper unavailable, falling back to faster-whisper: {_mlx_err}", "voice")

try:
    from faster_whisper import WhisperModel
    FASTER_WHISPER_AVAILABLE = True
except Exception as _faster_whisper_error:
    # Catch broad: the faster-whisper import chain can raise ValueError
    # (e.g. "psutil.__spec__ is not set") in some environments.
    WhisperModel = None
    debug_log(f"faster-whisper unavailable: {type(_faster_whisper_error).__name__}", "voice")


def _get_mlx_model_repo(model_name: str) -> str:
    """Get the MLX Community HuggingFace repo for a Whisper model."""
    # Map standard model names to MLX Community repos
    model_map = {
        "tiny": "mlx-community/whisper-tiny-mlx",
        "tiny.en": "mlx-community/whisper-tiny.en-mlx",
        "base": "mlx-community/whisper-base-mlx",
        "base.en": "mlx-community/whisper-base.en-mlx",
        "small": "mlx-community/whisper-small-mlx",
        "small.en": "mlx-community/whisper-small.en-mlx",
        "medium": "mlx-community/whisper-medium-mlx",
        "medium.en": "mlx-community/whisper-medium.en-mlx",
        "large": "mlx-community/whisper-large-v3-mlx",
        "large-v2": "mlx-community/whisper-large-v2-mlx",
        "large-v3": "mlx-community/whisper-large-v3-mlx",
        "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    }
    return model_map.get(model_name, f"mlx-community/whisper-{model_name}-mlx")


def _clear_corrupted_whisper_cache(error_message: str) -> bool:
    """Clear a corrupted Whisper model cache directory.

    Parses the CTranslate2 error message to find the snapshot directory,
    then verifies its parent ``models--`` directory belongs to the configured
    Hub cache before deleting it so the model can be
    re-downloaded cleanly (including blobs that may also be corrupt).

    Returns ``True`` if a cache directory was found and deleted.
    """
    import shutil

    # CTranslate2 error format:
    #   "Unable to open file 'model.bin' in model '/path/to/snapshots/hash'"
    match = re.search(
        r"unable to open file\s+'[^']+'\s+in model\s+'([^']+)'",
        error_message,
        re.IGNORECASE,
    )
    if not match:
        debug_log("could not parse cache path from error message", "voice")
        return False

    from pathlib import Path
    from huggingface_hub.constants import HF_HUB_CACHE

    snapshot_path = Path(match.group(1))
    model_dir = snapshot_path.parent.parent
    try:
        is_hub_snapshot = (
            snapshot_path.parent.name == "snapshots"
            and model_dir.name.startswith("models--")
            and not model_dir.is_symlink()
            and model_dir.parent.resolve() == Path(HF_HUB_CACHE).resolve()
            and model_dir.is_dir()
        )
    except (OSError, RuntimeError):
        is_hub_snapshot = False
    if not is_hub_snapshot:
        debug_log("Whisper recovery kept files outside a recognised Hub snapshot", "voice")
        return False

    try:
        shutil.rmtree(model_dir)
        debug_log(f"cleared corrupted Whisper cache: {model_dir}", "voice")
        return True
    except OSError as e:
        debug_log(f"failed to clear corrupted cache: {e}", "voice")
        return False


class _WhisperModelMemoryError(RuntimeError):
    """Local model allocation failed after file preparation."""


def _whisper_cpu_threads(cfg) -> int:
    """Physical-core-oriented thread count for faster-whisper on CPU.

    Ryzen 5 2400G has 4 cores / 8 threads; ctranslate2 scales best with
    physical cores. An explicit config value wins, otherwise cap the
    logical-CPU count at four.
    """
    configured = getattr(cfg, "whisper_cpu_threads", None)
    if configured:
        try:
            return max(1, int(configured))
        except (TypeError, ValueError):
            pass
    return max(1, min(4, os.cpu_count() or 4))


def _whisper_transcribe_kwargs(cfg, cpu_mode: bool) -> dict:
    """Shared faster-whisper decoding options (German, app VAD/endpoint)."""
    return {
        "language": "de",
        # The listener already performs endpoint/VAD segmentation. The
        # optional Whisper VAD is off by default to avoid duplicate
        # computation and clipped quiet starts; enable it via config if a
        # particular microphone needs the extra guard.
        "vad_filter": bool(getattr(cfg, "whisper_vad_filter", False)),
        # beam_size=1 is the fast greedy decoding path; the tiny model is
        # the accuracy/speed tradeoff chosen for this hardware.
        "beam_size": int(getattr(cfg, "whisper_beam_size", 1) or 1),
        "no_speech_threshold": getattr(cfg, "whisper_no_speech_threshold", 0.5),
        "condition_on_previous_text": False,
        "without_timestamps": cpu_mode,
    }


def _load_faster_whisper_model(model_name: str, *, device: str, compute_type: str,
                               cpu_threads: int):
    """Load complete local files after isolated preparation on every load path."""
    from .model_download import prepare_faster_whisper_model

    path = prepare_faster_whisper_model(model_name)
    model_label = "local model" if path == model_name else f"'{model_name}'"
    print(f"     🎤 Loading Whisper {model_label} (device={device}, compute={compute_type})...", flush=True)
    try:
        return WhisperModel(path, device=device, compute_type=compute_type,
                            cpu_threads=cpu_threads, local_files_only=True)
    except (MemoryError, RuntimeError) as error:
        if not isinstance(error, MemoryError) and not str(error).lower().startswith(
            "mkl_malloc: failed to allocate memory"
        ):
            raise
        debug_log("faster-whisper model memory allocation failed", "voice")
        detail = (
            "Could not allocate memory for Whisper. Close other applications or choose "
            "a smaller Whisper model in Settings, then restart Jarvis."
        )
        print(f"  ❌ Failed to load Whisper model: {detail}", flush=True)
        raise _WhisperModelMemoryError(detail) from None


@contextmanager
def _serialised_stream(stream):
    """Like ``with stream:`` but with lifecycle calls under portaudio_lock.

    sounddevice's context manager calls start() on enter and stop()/close()
    on exit; those are the thread-unsafe PortAudio lifecycle operations that
    must be serialised process-wide (see jarvis.utils.audio_lock).
    """
    with portaudio_lock:
        stream.start()
    try:
        yield stream
    finally:
        with portaudio_lock:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass


class VoiceListener(threading.Thread):
    """Main voice listening thread that orchestrates all voice processing."""

    def __init__(self, db: "Database", cfg, tts: Optional[Any],
                 dialogue_memory: "DialogueMemory", *,
                 on_low_confidence: Optional[Callable[[LowConfidenceEvent], None]] = None,
                 stt_manager=None):
        """
        Initialise voice listener.

        Args:
            db: Database instance for storage
            cfg: Configuration object
            tts: Text-to-speech engine (optional)
            dialogue_memory: Dialogue memory instance
            on_low_confidence: Optional per-segment rejection callback. Runs
                synchronously on the listener thread and must not block;
                consumers should enqueue work for their own thread if needed.
        """
        super().__init__(daemon=True)

        self.db = db
        self.cfg = cfg
        self.tts = tts
        self.dialogue_memory = dialogue_memory
        self._stt_manager = stt_manager
        self.on_low_confidence = on_low_confidence
        self._should_stop = False
        self._capture_pause_reasons = frozenset()
        configured_mode = str(getattr(cfg, "voice_control_mode", "wake_word") or "wake_word").lower()
        self._speech_mode = "push_to_talk" if configured_mode in ("ptt", "push_to_talk", "push-to-talk") else "wake_word"
        self._wake_mode_event = threading.Event()
        if self._speech_mode != "push_to_talk":
            self._wake_mode_event.set()
        self._capture_pause_reset_pending = False
        self._capture_generation = 0
        self._first_utterance = True  # Suppress turn separator before the very first transcription

        # Audio processing components
        self._whisper_backend: Optional[str] = None  # "mlx" or "faster-whisper"
        self._whisper_device: Optional[str] = None  # "cpu" or "cuda" (resolved from CTranslate2)
        self._stt_engine: str = str(getattr(cfg, "stt_engine", "vosk")).lower()
        if self._stt_engine not in ("vosk", "whisper", "auto"):
            self._stt_engine = "vosk"
        self._vosk: Optional[VoskSTT] = None
        self._vosk_available: bool = False
        self._mlx_model_repo: Optional[str] = None  # For MLX backend
        self.model: Optional[Any] = None  # WhisperModel for faster-whisper, None for MLX
        self._whisper_model_name = getattr(cfg, "whisper_model", "small")
        self._whisper_cpu_recovery_attempted = False
        self._slow_transcription_streak = 0
        self._slow_transcription_warned = False
        self.transcribe_lock = threading.Lock()  # Shared lock for Whisper model access
        self._audio_q: queue.Queue = queue.Queue(maxsize=64)
        self._transcription_jobs_q: queue.Queue = queue.Queue(maxsize=16)
        self._transcription_results_q: queue.Queue = queue.Queue(maxsize=8)
        self._transcription_worker_thread: Optional[threading.Thread] = None
        self._audio_worker_thread: Optional[threading.Thread] = None
        self._audio_state_lock = threading.RLock()
        self._audio_generation = 0
        self._pre_roll: deque = deque()

        # Audio callback monitoring (for debugging)
        self._callback_count = 0
        self._last_callback_log_time = 0
        self._pending_audio = None
        self._vad_error_logged = False
        self._reset_audio_health()

        # Voice activity detection
        self.is_speech_active = False
        self._silence_frames = 0
        self._utterance_frames: list = []
        self._frame_samples = 0
        self._samplerate = int(getattr(self.cfg, "sample_rate", 16000))
        self._vad: Optional = None

        # Initialise VAD if available
        if webrtcvad is not None and bool(getattr(self.cfg, "vad_enabled", True)):
            try:
                self._vad = webrtcvad.Vad(int(getattr(self.cfg, "vad_aggressiveness", 2)))
            except Exception:
                self._vad = None

        # Initialise modular components
        self.echo_detector = EchoDetector(
            echo_tolerance=float(getattr(self.cfg, "echo_tolerance", 0.3)),
            energy_spike_threshold=float(getattr(self.cfg, "echo_energy_threshold", 2.0))
        )

        self._shush_detector = None
        if np is not None and getattr(self.cfg, "shush_detection_enabled", False) is True:
            from .shush_detector import ShushDetector

            self._shush_detector = ShushDetector(
                sample_rate=self._samplerate,
                high_low_ratio=self.cfg.shush_high_low_ratio,
                energy_floor=self.cfg.shush_energy_floor,
                consecutive_frames=self.cfg.shush_consecutive_frames,
            )
            debug_log("shush detector enabled", "voice")

        self.state_manager = StateManager(
            hot_window_seconds=float(getattr(self.cfg, "hot_window_seconds", 3.0)),
            echo_tolerance=float(getattr(self.cfg, "echo_tolerance", 0.3)),
            voice_collect_seconds=float(getattr(self.cfg, "voice_collect_seconds", 2.0)),
            max_collect_seconds=float(getattr(self.cfg, "voice_max_collect_seconds", 60.0))
        )

        # Energy tracking for echo detection
        self._recent_audio_energy: deque = deque(maxlen=50)

        # Audio-level wake word detection timestamp
        self._wake_timestamp: Optional[float] = None

        # Rolling transcript buffer for context-aware processing
        # Used for both retention and context passed to intent judge
        self._buffer_duration = float(getattr(self.cfg, "transcript_buffer_duration_sec", 120.0))
        self._transcript_buffer = TranscriptBuffer(max_duration_sec=self._buffer_duration)
        debug_log(f"transcript buffer initialised ({self._buffer_duration}s)", "voice")

        # Intent judge (full context, larger model) - always used when available
        self._intent_judge = create_intent_judge(self.cfg)
        if self._intent_judge is not None:
            debug_log(f"intent judge initialised (model: {self._intent_judge.config.model})", "voice")
        else:
            debug_log("intent judge unavailable, using simple wake word detection", "voice")

        # Thinking tune player
        self._tune_player: Optional = None
        self._feedback_state_owner = None
        self._active_playback = None
        if self.tts is not None:
            self.tts.set_playback_callbacks(self.on_playback_started, self.on_playback_finished)

    def stop(self) -> None:
        """Stop the voice listener."""
        self._should_stop = True
        self.state_manager.stop()
        self._stop_thinking_tune()

    @property
    def capture_paused(self) -> bool:
        return bool(self._capture_pause_reasons)

    def is_capture_paused(self, reason: str) -> bool:
        return reason in self._capture_pause_reasons

    def set_capture_paused(self, reason: str, paused: bool) -> None:
        """Pause one capture consumer without clearing other consumers' pauses."""
        if not isinstance(reason, str) or not reason or not isinstance(paused, bool):
            raise ValueError("Capture pause requires a reason and Boolean state")
        with self._audio_state_lock:
            reasons = (self._capture_pause_reasons | {reason} if paused
                       else self._capture_pause_reasons - {reason})
            if reasons == self._capture_pause_reasons:
                return
            self._capture_pause_reasons = frozenset(reasons)
            self._capture_generation += 1
            self._clear_audio_buffers()
            self._capture_pause_reset_pending = True
            debug_log(f"capture pause {reason}: {paused}, capture paused: {self.capture_paused}", "voice")

    def apply_capture_pause_reset(self) -> None:
        """Clear invalidated engagement context on the serial listener thread."""
        with self._audio_state_lock:
            if self.capture_paused or not self._capture_pause_reset_pending:
                return
            self._capture_pause_reset_pending = False
            self._transcript_buffer.clear()
            self.state_manager.reset_engagement()

    def _start_thinking_tune(self) -> None:
        """Start the thinking tune when processing a query."""
        if (self.cfg.tune_enabled and
            self._tune_player is None and
            (self.tts is None or not self.tts.is_speaking())):
            from ..output.tune_player import TunePlayer
            self._tune_player = TunePlayer(enabled=True)
            self._tune_player.start_tune()

    def _stop_thinking_tune(self) -> None:
        """Stop acknowledgement audio and release only its own visual feedback."""
        if self._tune_player is not None:
            self._tune_player.stop_tune()
            self._tune_player = None
        if self._feedback_state_owner is not None:
            manager, owner = self._feedback_state_owner
            self._feedback_state_owner = None
            manager.release_state(owner)

    def _set_face_state_listening(self) -> None:
        """Own acknowledgement feedback without replacing dictation or playback."""
        try:
            from jarvis.activity import get_jarvis_state, JarvisState
            manager = get_jarvis_state()
            owner = manager.acquire_state(
                JarvisState.LISTENING, restore_state=JarvisState.IDLE,
                protected_states={JarvisState.SPEAKING, JarvisState.DICTATING,
                                  JarvisState.DICTATION_PROCESSING},
            )
            if owner is not None:
                self._feedback_state_owner = manager, owner
        except Exception as exc:
            debug_log(f'Listening feedback unavailable: {type(exc).__name__}', 'voice')

    def on_playback_started(self, request, duration: float) -> None:
        """Track the exact utterance entering playback, independently of its source."""
        with self._audio_state_lock:
            self._active_playback = request
            energy = self._recent_audio_energy
            baseline = sum(energy) / len(energy) if energy else 0.0045
            self.echo_detector.track_tts_start(request.text, baseline, exact_duration=duration)

    def on_playback_finished(self, request, outcome: str) -> None:
        """Finish only the echo window belonging to this playback."""
        with self._audio_state_lock:
            if self._active_playback is request:
                self._active_playback = None
                self.echo_detector.track_tts_finish()

    def activate_hot_window(self) -> None:
        """Activate hot window after TTS completion."""
        debug_log("TTS completed, checking hot window activation", "voice")

        if not self.cfg.hot_window_enabled:
            debug_log("hot window disabled in config, skipping", "voice")
            return

        # Schedule delayed hot window activation
        debug_log(f"scheduling hot window activation (echo_tolerance={self.state_manager.echo_tolerance}s, hot_window={self.state_manager.hot_window_seconds}s)", "voice")
        self.state_manager.schedule_hot_window_activation(self.cfg.voice_debug)

    def _process_transcript(
        self, text: str, utterance_energy: float = 0.0,
        utterance_start_time: float = 0.0, utterance_end_time: float = 0.0,
        *, language: Optional[str], generation: int,
        captured_during_tts: bool, captured_tts_start_time: float,
    ) -> None:
        """
        Process a transcript from speech recognition.

        Args:
            text: Transcribed text from audio
            utterance_energy: Pre-calculated energy from the utterance frames
        """
        if not self._transcription_is_current(generation):
            return
        if not text or not text.strip():
            # Check for timeouts
            if self.state_manager.check_collection_timeout():
                query = self.state_manager.clear_collection()
                if query.text.strip():
                    self._dispatch_query(query.text, language=query.language, generation=generation)

            # Check hot window expiry
            self.state_manager.check_hot_window_expiry(self.cfg.voice_debug)
            return

        accepted_text = text.strip()
        text_lower = accepted_text.lower()

        # Reset wake timestamp — it must reflect only the current utterance.
        # If this utterance contains a wake word, the early-beep check below
        # will set it. Without this reset, a prior rejected wake-worded
        # utterance would vouch for subsequent unrelated utterances via the
        # `_wake_timestamp is not None` guard in the intent-judge accept path.
        self._wake_timestamp = None

        start_time_str = datetime.fromtimestamp(utterance_start_time).strftime('%H:%M:%S.%f')[:-3] if utterance_start_time > 0 else "N/A"
        end_time_str = datetime.fromtimestamp(utterance_end_time).strftime('%H:%M:%S.%f')[:-3] if utterance_end_time > 0 else "N/A"
        debug_log(f"heard: '{text}' (utterance from {start_time_str} to {end_time_str})", "voice")

        # A queued transcript keeps the TTS context from audio capture.
        received_during_tts = captured_during_tts
        same_tts_context = self.echo_detector._tts_start_time == captured_tts_start_time
        active_tts_overlapped = (
            received_during_tts
            and bool(self.tts and self.tts.is_speaking())
            and same_tts_context
        )

        # --- Early echo check + early beep ---
        # Check for echo BEFORE starting beep and BEFORE intent judge.
        # This prevents: false beeps on echo, intent judge blocking the audio
        # loop for seconds on echo, and hot window extending from echo resets.
        if not active_tts_overlapped:
            in_hot_window = self.state_manager.was_speech_during_hot_window(
                utterance_start_time, utterance_end_time
            )
            if in_hot_window:
                # Fuzzy echo check — instant, no intent judge needed.
                # Only catches pure echo (transcript ≈ TTS text). Mixed
                # echo+speech chunks (user spoke over echo) go to the
                # intent judge which can classify user engagement.
                last_tts_text = self.echo_detector._last_tts_text if same_tts_context else ""
                if last_tts_text:
                    is_pure_echo = self.echo_detector.is_hot_window_echo(text_lower, last_tts_text)
                    if is_pure_echo:
                        # Before rejecting, try to salvage user speech appended
                        # after the echo prefix. Whisper commonly merges the tail
                        # of TTS echo with the user's follow-up into a single
                        # transcript; without salvage, the user's real speech
                        # would be dropped before the intent judge ever sees it.
                        # Try exact-word cleanup first (cheapest, most precise),
                        # then fall back to the rightmost-boundary scan which
                        # handles Whisper mis-transcriptions at the echo/speech
                        # join ("explores" → "laws") that exact matching can't.
                        salvaged = self.echo_detector.cleanup_leading_echo(accepted_text)
                        if salvaged == accepted_text:
                            salvaged_alt = self.echo_detector.salvage_after_echo_tail(accepted_text)
                            if salvaged_alt:
                                salvaged = salvaged_alt
                        # Require ≥ min_salvage_words to avoid treating Whisper's
                        # echo-tail hallucinations ("…regions like Steneti") as
                        # genuine user speech. The threshold lives on the echo
                        # detector so every salvage site shares one policy.
                        min_words = self.echo_detector.min_salvage_words
                        if (salvaged != accepted_text
                                and len(salvaged.split()) >= min_words):
                            debug_log(
                                f"salvaged user speech from hot-window echo+speech "
                                f"chunk: '{salvaged}'",
                                "voice",
                            )
                            print(
                                f"  ✂️ Stripped echo prefix, kept: \"{salvaged[:60]}"
                                f"{'...' if len(salvaged) > 60 else ''}\"",
                                flush=True,
                            )
                            self._transcript_buffer.update_last_segment_text(salvaged)
                            # Collection keeps source casing; matching uses its lower-case view.
                            accepted_text = salvaged
                            text_lower = accepted_text.lower()
                        else:
                            debug_log(f"🔇 Early echo rejection: \"{text_lower}\"", "voice")
                            print(f"  🔇 Heard (echo): \"{text_lower[:50]}{'...' if len(text_lower) > 50 else ''}\"", flush=True)
                            return

                # Non-echo (or salvaged) in hot window — start beep
                self._start_thinking_tune()
                self._set_face_state_listening()
                debug_log("early beep: hot window active", "voice")
            else:
                # Not in hot window — check for wake word
                wake_word = getattr(self.cfg, "wake_word", "jarvis")
                aliases = list(set(getattr(self.cfg, "wake_aliases", [])) | {wake_word})
                fuzzy_ratio = float(getattr(self.cfg, "wake_fuzzy_ratio", 0.78))
                if is_wake_word_detected(text_lower, wake_word, aliases, fuzzy_ratio):
                    self._wake_timestamp = utterance_start_time
                    self._start_thinking_tune()
                    self._set_face_state_listening()
                    debug_log("early beep: wake word detected", "voice")

        # Preparation accepts configured cancellation without claiming echo or engagement.
        preparing_request = (
            self.tts.preparing_request_at(utterance_end_time)
            if self.tts and self.tts.enabled and not received_during_tts else None
        )
        if self.tts and self.tts.enabled and (active_tts_overlapped or preparing_request is not None):
            # Stop command detection (fast, text-based)
            stop_commands = self.cfg.stop_commands
            stop_ratio = self.cfg.stop_command_fuzzy_ratio
            if is_stop_command(text_lower, stop_commands, stop_ratio):
                if active_tts_overlapped and is_stop_command_echo(text_lower, self.echo_detector._last_tts_text, stop_commands, stop_ratio):
                    debug_log("ignored stop command contained in literal TTS echo", "echo")
                    print(f'  🔇 Heard (echo): "{text_lower[:50]}"', flush=True)
                    return
                debug_log(f"stop command detected during TTS: {text_lower} (energy: {utterance_energy:.4f})", "voice")
                from ..tools.builtin.timer import stop_all_alarms
                stop_all_alarms()
                if active_tts_overlapped:
                    self.tts.interrupt()
                else:
                    preparing_request.interrupt()
                try:
                    while not self._audio_q.empty():
                        self._audio_q.get_nowait()
                except Exception:
                    pass
                return

        if (not active_tts_overlapped
                and is_stop_command(text_lower, self.cfg.stop_commands,
                                    self.cfg.stop_command_fuzzy_ratio)):
            from ..tools.builtin.timer import get_alarm_registry, stop_all_alarms
            if get_alarm_registry().active_at(utterance_end_time):
                if (received_during_tts and same_tts_context
                        and is_stop_command_echo(text_lower, self.echo_detector._last_tts_text,
                                                 self.cfg.stop_commands, self.cfg.stop_command_fuzzy_ratio)):
                    debug_log("ignored delayed timer speech containing a literal stop echo", "echo")
                    return
                debug_log("configured stop dismisses a captured timer alarm", "voice")
                stop_all_alarms()
                self._stop_thinking_tune()
                return

        if self.tts and self.tts.enabled and active_tts_overlapped:
            # Echo rejection during active TTS
            should_reject = self.echo_detector.should_reject_as_echo(
                text_lower, utterance_energy, True,
                getattr(self.cfg, 'tts_rate', 200), utterance_start_time
            )
            if should_reject:
                # Try to salvage user speech appended after echo
                salvaged = self.echo_detector.cleanup_leading_echo_during_tts(
                    accepted_text,
                    getattr(self.cfg, 'tts_rate', 200),
                    utterance_start_time,
                )
                min_words = self.echo_detector.min_salvage_words
                if (salvaged and salvaged.strip() and salvaged != accepted_text
                        and len(salvaged.split()) >= min_words):
                    debug_log(f"salvaged user speech from echo during TTS: '{salvaged}'", "voice")
                    self._transcript_buffer.update_last_segment_text(salvaged)
                    accepted_text = salvaged
                    text_lower = accepted_text.lower()
                else:
                    debug_log(f"echo rejected during TTS: '{text_lower[:50]}'", "echo")
                    print(f"  🔇 Heard (echo): \"{text_lower[:50]}{'...' if len(text_lower) > 50 else ''}\"", flush=True)
                    return

        # Salvage user speech from merged echo+speech chunks.
        # When Whisper delivers a single transcript containing TTS echo followed by
        # user speech (e.g. "I can only provide... Well you can search for it"), the
        # echo portion was captured during TTS but the transcript arrives after TTS
        # finishes. Try to strip the leading echo and use just the user's speech.
        # Skip entirely if there's no prior TTS — nothing to match against.
        last_tts_text_for_salvage = self.echo_detector._last_tts_text if same_tts_context else ""
        last_tts_finish = self.echo_detector._last_tts_finish_time if same_tts_context else 0.0
        # Use echo_tolerance as buffer — speaker/mic latency means the utterance
        # may start slightly after TTS finish yet still contain the echo.
        echo_tol = self.echo_detector.echo_tolerance
        if (last_tts_text_for_salvage and last_tts_finish > 0
                and utterance_start_time > 0
                and utterance_start_time < last_tts_finish + echo_tol):
            salvaged = self.echo_detector._salvage_suffix_from_echo(
                accepted_text,
                getattr(self.cfg, 'tts_rate', 200),
                utterance_start_time,
            )
            # If the prefix-based salvage fails or truncates too aggressively
            # (Whisper-mangled echo boundary → exact cleanup misses; fuzzy
            # prefix iteration prefers shortest suffix), fall through to the
            # rightmost-boundary scan which recovers the full follow-up.
            boundary_salvaged = self.echo_detector.salvage_after_echo_tail(accepted_text)
            if boundary_salvaged and (
                salvaged is None or salvaged == accepted_text
                or len(boundary_salvaged.split()) > len(salvaged.split())
            ):
                salvaged = boundary_salvaged
            min_words = self.echo_detector.min_salvage_words
            if (salvaged and salvaged.strip() and salvaged != accepted_text
                    and len(salvaged.split()) >= min_words):
                debug_log(f"salvaged user speech from merged echo+speech chunk: '{salvaged}'", "voice")
                self._transcript_buffer.update_last_segment_text(salvaged)
                accepted_text = salvaged
                text_lower = accepted_text.lower()

        # Check hot window expiry
        self.state_manager.check_hot_window_expiry(self.cfg.voice_debug)

        # Intent judge — the single decision-maker for all post-TTS input.
        # Gets full transcript context, last TTS text, and hot window state.
        # Handles: echo detection, wake word queries, hot window follow-ups.
        # During active TTS, skip short utterances (<=3 words) as those are
        # handled by stop command detection above.
        is_speaking_now = active_tts_overlapped
        intent_judgment = None

        # Determine if this could be a hot window follow-up.
        # Only use formal hot window state — no time-based grace period.
        # The state manager already handles the timing (echo_tolerance
        # delay before activation, hot_window_seconds before expiry).
        # A generous grace period caused false hot window claims after
        # the user had already seen "Returning to wake word mode".
        could_be_hot_window = self.state_manager.was_speech_during_hot_window(
            utterance_start_time, utterance_end_time
        )

        # Use the upgraded intent judge if available (with full transcript context)
        # Allow during TTS for longer utterances (>3 words) that might be user responses
        word_count = len(text_lower.split())
        skip_intent_judge_during_tts = is_speaking_now and word_count <= 3

        # Gate the intent judge on an engagement signal. Without this check the
        # judge was called on every ambient utterance, blocking the audio loop
        # for up to `timeout_sec` on each background chatter — which could
        # cascade into UI freezes when many utterances queued up during a slow
        # or loaded Ollama. The judge adds value only when one of:
        #   1. A wake word was detected in the current utterance
        #   2. We are in (or pending) a hot window following TTS
        #   3. TTS is currently speaking (intent judge can catch responses / stops
        #      that the fast text-based stop command check missed)
        has_engagement_signal = (
            self._wake_timestamp is not None
            or could_be_hot_window
            or is_speaking_now
        )

        if not has_engagement_signal:
            debug_log(
                f"skipping intent judge — no wake word, no hot window, no TTS "
                f"(ambient: \"{text_lower[:40]}{'...' if len(text_lower) > 40 else ''}\")",
                "voice",
            )

        if (
            not skip_intent_judge_during_tts
            and has_engagement_signal
            and self._intent_judge is not None
            and self._intent_judge.available
        ):
            # Get recent transcript segments for context (full buffer)
            context_segments = self._transcript_buffer.get_last_seconds(self._buffer_duration)

            # Get TTS context for echo detection
            last_tts_text = (self.echo_detector._last_tts_text or "") if same_tts_context else ""
            last_tts_finish_time = (self.echo_detector._last_tts_finish_time or 0.0) if same_tts_context else 0.0

            intent_judgment = self._intent_judge.judge(
                segments=context_segments,
                wake_timestamp=self._wake_timestamp,
                last_tts_text=last_tts_text,
                last_tts_finish_time=last_tts_finish_time,
                in_hot_window=could_be_hot_window,
                current_text=accepted_text if could_be_hot_window else text_lower,
            )

            if not self._transcription_is_current(generation):
                debug_log("discarded intent result after voice generation invalidation", "voice")
                self._stop_thinking_tune()
                return

            if intent_judgment is not None:
                # Log intent judge decision for user visibility
                mode_str = "hot window" if could_be_hot_window else "wake word"
                if intent_judgment.directed:
                    print(f"  🧠 Intent ({mode_str}): directed → \"{accepted_text}\"", flush=True)
                else:
                    print(f"  🧠 Intent ({mode_str}): not directed ({intent_judgment.reasoning})", flush=True)
            else:
                reason = self._intent_judge.last_failure_reason or "no segments or unavailable"
                print(f"  🧠 Intent judge: unavailable ({reason})", flush=True)
                debug_log(f"intent judge returned None — falling back ({reason})", "voice")
                if could_be_hot_window and (
                    accepted_text != text.strip() or _continues_exchange(accepted_text, last_tts_text)
                ):
                    is_pure_echo = self.echo_detector.is_hot_window_echo(text_lower, last_tts_text)
                    if not is_pure_echo:
                        print(f"  🧠 Intent fallback: accepting hot window speech", flush=True)
                        debug_log(f"✅ Hot window fallback (judge unavailable): \"{text_lower}\"", "voice")
                        self.state_manager.cancel_hot_window_activation()
                        self._transcript_buffer.mark_segment_processed(text_lower)
                        self._clear_audio_buffers()
                        self.state_manager.start_collection(accepted_text, language=language)
                        self._start_thinking_tune()
                        try:
                            print(f"\n✨ Working on it: {self.state_manager.get_pending_query()}")
                        except Exception:
                            pass
                        return

            if intent_judgment is not None:
                # If judge says stop command, interrupt TTS
                if intent_judgment.stop and active_tts_overlapped:
                    debug_log(f"🛑 Intent judge detected stop command", "voice")
                    from ..tools.builtin.timer import stop_all_alarms
                    stop_all_alarms()
                    self.tts.interrupt()
                    return

                if intent_judgment.directed and not intent_judgment.stop:
                    # A directed verdict cannot turn assistant echo into a query.
                    if could_be_hot_window and last_tts_text:
                        if self.echo_detector.is_hot_window_echo(text_lower, last_tts_text):
                            debug_log("🔇 Directed echo rejected", "voice")
                            self._stop_thinking_tune()
                            return
                    if self._wake_timestamp is not None or (
                        could_be_hot_window and intent_judgment.confidence != "low"
                    ):
                        debug_log(f"✅ Intent judge accepted ({intent_judgment.confidence})", "voice")
                        self.state_manager.cancel_hot_window_activation()
                        self._transcript_buffer.mark_segment_processed(text_lower)
                        self._clear_audio_buffers()
                        self.state_manager.start_collection(accepted_text, language=language)
                        self._start_thinking_tune()
                        print(f"\n✨ Working on it: {self.state_manager.get_pending_query()}")
                        return
                    debug_log("Insufficient evidence of address without a wake word", "voice")

                # Engagement timing cannot turn another person's speech into a request.
                if not intent_judgment.directed and intent_judgment.confidence == "high":
                    debug_log("intent judge rejected directedness", "voice")
                    self._stop_thinking_tune()
                    return
                else:
                    # For inconclusive results, fall through to wake word detection
                    debug_log(f"⏭️ Intent judge inconclusive ({intent_judgment.confidence}), checking wake word", "voice")

        # Priority 4: Wake word detection (fallback when intent judge unavailable/inconclusive)
        wake_word = getattr(self.cfg, "wake_word", "jarvis")
        aliases = set(getattr(self.cfg, "wake_aliases", [])) | {wake_word}
        fuzzy_ratio = float(getattr(self.cfg, "wake_fuzzy_ratio", 0.78))

        wake_detected = is_wake_word_detected(text_lower, wake_word, list(aliases), fuzzy_ratio)
        debug_log(f"wake word check: '{wake_word}' in '{text_lower}' → {wake_detected}", "voice")

        if wake_detected:
            # Cancel any pending hot window activation when new query starts
            self.state_manager.cancel_hot_window_activation()

            # Mark the current segment as processed to prevent repeat engagement
            self._transcript_buffer.mark_segment_processed(text_lower)

            # Clear audio buffers to prevent concatenation issues
            self._clear_audio_buffers()

            self.state_manager.start_collection(accepted_text, language=language)

            # Start thinking tune and show processing message
            self._start_thinking_tune()
            try:
                print(f"\n✨ Working on it: {self.state_manager.get_pending_query()}")
            except Exception:
                pass
            return

        # Priority 5: Collection mode handling
        if self.state_manager.is_collecting():
            self.state_manager.add_to_collection(accepted_text, language=language)
            return

        # Priority 6: Non-wake input (ignore)
        # Provide clear debug info about why input was ignored
        intent_info = ""
        if intent_judgment is not None:
            intent_info = f", intent={intent_judgment.directed}/{intent_judgment.confidence}"

        # Stop any early-started beep since we're not processing this input
        self._stop_thinking_tune()

        if received_during_tts:
            # User spoke during TTS but it wasn't a stop command - this is likely a response
            # to a TTS question that arrived before hot window activated
            debug_log(f"input ignored (during TTS, not a stop command{intent_info}): {text_lower}", "voice")
            try:
                print(f"  ⏳ Heard during TTS (waiting for hot window): \"{text_lower[:50]}{'...' if len(text_lower) > 50 else ''}\"", flush=True)
            except Exception:
                pass
        else:
            debug_log(f"input ignored (no wake word{intent_info}): {text_lower}", "voice")

    def _dispatch_query(self, query: str, *, language: Optional[str], generation: int) -> None:
        """
        Dispatch a complete query to the reply engine.

        Args:
            query: Complete user query to process
            language: Detected language captured with this accepted query
        """
        if not self._transcription_is_current(generation):
            return
        debug_log(f"dispatching query (language: {language}): '{query}'", "voice")
        from .speech_context import SpeechContext
        speech_context = SpeechContext.capture(
            self._transcript_buffer.get_last_seconds(self._buffer_duration),
            current_text=query,
            last_tts=self.echo_detector._last_tts_text or "",
            assistant_names=(self.cfg.wake_word, *self.cfg.wake_aliases),
        )
        debug_log(f"📎 Speech context snapshot: {len(speech_context.segments)} segments", "voice")

        # Clear audio buffers to prevent stale audio from next query
        self._clear_audio_buffers()

        from jarvis.activity import get_jarvis_state, JarvisState
        from ..reply.engine import run_reply_engine
        from ..daemon import query_lock

        manager = get_jarvis_state()
        owner = manager.acquire_state(
            JarvisState.THINKING, restore_state=JarvisState.IDLE,
            protected_states={JarvisState.DICTATING, JarvisState.DICTATION_PROCESSING},
        )
        transferred = False

        def release_query(outcome=None):
            if owner is not None:
                released = manager.release_state(owner)
                debug_log(f'Voice thinking cleanup: released={released}', 'voice')

        def on_complete():
            with self._audio_state_lock:
                if self._transcription_is_current(generation):
                    self.activate_hot_window()

        try:
            failed = False
            try:
                # Voice and text share one conversation and reply-engine lock.
                with query_lock():
                    if not self._transcription_is_current(generation):
                        debug_log('Discarded voice dispatch after query-lock wait', 'voice')
                        return
                    reply = run_reply_engine(
                        self.db, self.cfg, None, query, self.dialogue_memory,
                        language=language, speech_context=speech_context,
                        spoken_output=bool(self.tts and self.tts.enabled),
                    )
            except Exception as exc:
                print(f"\n  ❌ Reply engine error: {exc}", flush=True)
                debug_log(f'Reply engine exception: {exc}', 'voice')
                failed = True
                reply = 'Sorry, I encountered an error processing your request.'

            self._stop_thinking_tune()
            if not self._transcription_is_current(generation):
                debug_log('Discarded voice reply after generation invalidation', 'voice')
                return
            if reply and self.tts is not None and self.tts.enabled:
                debug_log(f'Queueing voice output ({len(reply)} chars)', 'voice')
                self.tts.speak(reply, completion_callback=None if failed else on_complete,
                               terminal_callback=release_query)
                transferred = True
        finally:
            self._stop_thinking_tune()
            if not transferred:
                release_query()

    def _calculate_audio_energy(self, frames: list) -> float:
        """Calculate RMS energy from audio frames."""
        if not frames or np is None:
            return 0.0
        try:
            audio_data = np.concatenate(frames)
            rms = float(np.sqrt(np.mean(np.square(audio_data))))
            return rms
        except Exception:
            return 0.0

    def _clear_audio_buffers(self) -> None:
        """Clear all audio buffers and reset speech state.

        Call this on state transitions to prevent old audio from being
        incorrectly concatenated with new input.
        """
        with self._audio_state_lock:
            self._audio_generation += 1
            self._utterance_frames = []
            self._pre_roll.clear()
            self._pending_audio = None
            self.is_speech_active = False
            self._silence_frames = 0

            # Clear wake detection state
            self._wake_timestamp = None

            # Drain the audio queue
            try:
                while not self._audio_q.empty():
                    self._audio_q.get_nowait()
            except Exception:
                pass

            debug_log("audio buffers cleared", "voice")

    def _is_speech_frame(self, frame) -> bool:
        """Determine if audio frame contains speech."""
        if np is None:
            return True

        # Track energy for echo detection
        rms = float(np.sqrt(np.mean(np.square(frame))))
        self._recent_audio_energy.append(rms)

        if self._vad is None:
            return rms >= float(getattr(self.cfg, "voice_min_energy", 0.0045))

        # Use WebRTC VAD
        try:
            vad_audio = _resample(frame.flatten(), getattr(self, "_stream_samplerate", self._samplerate), 16000)
            pcm16 = np.clip(vad_audio * 32768.0, -32768, 32767).astype(np.int16).tobytes()
            return bool(self._vad.is_speech(pcm16, 16000))
        except Exception as exc:
            if not self._vad_error_logged:
                self._vad_error_logged = True
                debug_log(f"VAD rejected audio frame: {exc}", "voice")
                print("  ⚠️  Speech detection failed; using audio-level detection. Enable voice_debug for details.", flush=True)
            return rms >= float(getattr(self.cfg, "voice_min_energy", 0.0045))

    def _emit_low_confidence(self, event: LowConfidenceEvent) -> None:
        """Notify a consumer without allowing its failure to interrupt listening."""
        if self.on_low_confidence is None:
            return
        try:
            self.on_low_confidence(event)
        except Exception as exc:
            debug_log(f"low-confidence callback failed ({type(exc).__name__})", "voice")

    def _filter_noisy_segments(self, segments):
        """Filter out low-confidence Whisper segments."""
        min_confidence = getattr(self.cfg, "whisper_min_confidence", 0.3)
        marginal_threshold = min_confidence / 3  # Show user-visible log for marginal confidence
        # Threshold above which a segment is considered non-speech (hallucination during silence).
        # Checked independently of avg_logprob because Whisper can be confident about a
        # hallucinated phrase even when no real speech is present.
        no_speech_threshold = getattr(self.cfg, "whisper_no_speech_threshold", 0.5)
        filtered = []
        low_confidence_events = []

        for seg in segments:
            # Hard filter: high no_speech_prob means no real speech regardless of logprob.
            if hasattr(seg, 'no_speech_prob') and is_whisper_hallucination(seg.no_speech_prob, no_speech_threshold):
                debug_log(
                    f"segment filtered (no_speech_prob={seg.no_speech_prob:.2f}): '{seg.text[:50]}'",
                    "voice",
                )
                continue

            confidence = None
            if hasattr(seg, 'avg_logprob'):
                confidence = min(1.0, max(0.0, (seg.avg_logprob + 1.0)))
            elif hasattr(seg, 'no_speech_prob'):
                confidence = 1.0 - seg.no_speech_prob

            if confidence is not None and confidence < min_confidence:
                if self.on_low_confidence is not None:
                    low_confidence_events.append(LowConfidenceEvent(confidence, seg.text))
                if confidence >= marginal_threshold:
                    # Marginal confidence - show in log viewer (not debug)
                    print(f"🔇 Low confidence ({confidence:.2f}): \"{seg.text.strip()[:50]}...\"", flush=True)
                else:
                    # Very low confidence - debug only
                    debug_log(f"segment filtered (confidence={confidence:.2f}): '{seg.text}'", "voice")
                continue

            filtered.append(seg)

        return filtered, tuple(low_confidence_events)

    def _is_repetitive_hallucination(self, text: str) -> bool:
        """
        Detect repetitive hallucinations that Whisper produces on quiet/ambiguous audio.

        Common patterns include repeated single words like "don't don't don't..."
        or repeated short phrases. Also detects character-level repetition patterns
        like "Jろ Jろ Jろ..." which may appear with or without spaces.

        Args:
            text: Transcribed text to check

        Returns:
            True if the text appears to be a hallucination
        """
        from collections import Counter

        if not text:
            return False

        text_stripped = text.strip()
        if len(text_stripped) < 6:
            return False

        # --- Character-level repetition detection ---
        # Remove all whitespace to detect patterns like "Jろ Jろ Jろ" or "JろJろJろ"
        text_no_space = re.sub(r'\s+', '', text_stripped.lower())

        # Look for repeating patterns of 1-5 characters appearing 3+ times consecutively
        # This catches "JろJろJろJろ" (pattern "Jろ" repeating)
        for pattern_len in range(1, 6):
            if len(text_no_space) < pattern_len * 3:
                continue

            # Check if text is mostly composed of a repeating pattern
            for start in range(pattern_len):
                pattern = text_no_space[start:start + pattern_len]
                if not pattern:
                    continue

                # Count how many times this pattern repeats consecutively from this start position
                remaining = text_no_space[start:]
                repeat_count = 0
                pos = 0
                while pos + pattern_len <= len(remaining) and remaining[pos:pos + pattern_len] == pattern:
                    repeat_count += 1
                    pos += pattern_len

                # If pattern repeats 4+ times and covers most of the string, it's a hallucination
                covered_chars = repeat_count * pattern_len
                coverage = covered_chars / len(text_no_space) if text_no_space else 0

                if repeat_count >= 4 and coverage >= 0.6:
                    debug_log(f"char-level repetition detected: pattern '{pattern}' repeats {repeat_count}x, coverage={coverage:.0%}", "voice")
                    return True

        # --- Word-level repetition detection (existing logic) ---
        words = text_stripped.lower().split()
        if len(words) < 4:
            return False

        # Strip punctuation from words for comparison (handles "word..." vs "word")
        clean_words = [re.sub(r'[^\w]', '', w) for w in words]
        clean_words = [w for w in clean_words if w]  # Remove empty strings

        if len(clean_words) < 4:
            return False

        word_counts = Counter(clean_words)
        most_common_word, most_common_count = word_counts.most_common(1)[0]

        # If a single word makes up more than 50% of all words and appears 4+ times
        if most_common_count >= 4 and most_common_count / len(clean_words) > 0.5:
            debug_log(f"repetitive hallucination detected: '{most_common_word}' repeated {most_common_count}x in '{text[:50]}...'", "voice")
            return True

        # Check for repeated consecutive sequences (e.g., "don don don" or "stop stop stop")
        # Look for any word repeated 3+ times consecutively
        consecutive_count = 1
        for i in range(1, len(clean_words)):
            if clean_words[i] == clean_words[i-1]:
                consecutive_count += 1
                if consecutive_count >= 3:
                    debug_log(f"consecutive repetition detected: '{clean_words[i]}' repeated {consecutive_count}+ times", "voice")
                    return True
            else:
                consecutive_count = 1

        return False

    def _check_query_timeout(self) -> None:
        """Check if there's a pending query that has timed out, and check hot window expiry."""
        generation = self._capture_generation
        self.apply_capture_pause_reset()
        if self.state_manager.check_collection_timeout():
            query = self.state_manager.clear_collection()
            if query.text.strip():
                self._dispatch_query(query.text, language=query.language, generation=generation)

        # Also check hot window expiry - this ensures the timeout is enforced
        # even when there's no audio being processed
        self.state_manager.check_hot_window_expiry(self.cfg.voice_debug)

    def _reset_audio_health(self, now=None):
        now = time.monotonic() if now is None else now
        self._audio_started = now
        self._last_audio_callback = now
        self._last_health_check = now
        self._input_levels = InputSignalLevels()
        self._input_health_generation = self._capture_generation
        self._input_level_state = None
        self._audio_frames_seen = 0
        self._speech_frames_seen = 0
        self._audio_dropped = 0
        self._callback_status = ''
        self._audio_callback_error = ''
        self._audio_health_warning = None

    def _check_audio_health(self, now=None):
        """Report capture failures outside the real-time callback, without recording audio."""
        now = time.monotonic() if now is None else now
        if self.capture_paused or self._input_health_generation != self._capture_generation:
            self._reset_audio_health(now)
            return
        if now - self._last_health_check < 5:
            return
        self._last_health_check = now
        warning = None
        if now - self._last_audio_callback >= 5:
            warning = 'No microphone callbacks in the last 5 seconds'
        elif not self._input_levels.samples:
            warning = 'Microphone callbacks are arriving, but no samples were processed'
        elif self._input_levels.mono_peak <= 1e-7 and now - self._audio_started >= 10:
            warning = ('Input channels have signal but mono is silent'
                       if self._input_levels.max_channel_peak > 1e-7
                       else 'Microphone is delivering silent samples')
        if warning and warning != self._audio_health_warning:
            print(f"  ⚠️  {warning}. Check the selected input, mute and recording permissions.", flush=True)
            if sys.platform.startswith('linux'):
                print("     🎤 Check PipeWire/PulseAudio recording-source routing (pavucontrol or wpctl status); avoid monitor/output sources.", flush=True)
        elif not warning and self._audio_health_warning:
            print("  ✅ Microphone audio is arriving again.", flush=True)
        level_state = (warning, bool(self._input_levels.samples))
        details = self._input_levels.describe()
        if level_state != self._input_level_state:
            print(f"  🎤 Input signal: callbacks_total={self._callback_count}, {details}", flush=True)
        self._input_level_state = level_state
        self._audio_health_warning = warning
        if self._callback_status or self._audio_callback_error or self._audio_dropped:
            print(f"  ⚠️  Audio capture: {self._callback_status or self._audio_callback_error or 'queue full'}; {self._audio_dropped} blocks dropped.", flush=True)
            self._callback_status = self._audio_callback_error = ''
            self._audio_dropped = 0
        if self.cfg.voice_debug:
            debug_log(
                f"Audio capture: callbacks={self._callback_count}, frames={self._audio_frames_seen}, "
                f"speech_frames={self._speech_frames_seen}, {details}, "
                f"rate={self._stream_samplerate} Hz", "voice",
            )
        self._input_levels = InputSignalLevels()

    def _start_transcription_worker(self) -> None:
        if self._should_stop or self._transcription_worker_thread is not None:
            return
        self._transcription_worker_thread = threading.Thread(
            target=self._run_transcription_worker,
            daemon=True,
            name="jarvis-whisper-transcription",
        )
        self._transcription_worker_thread.start()
        debug_log("started serial Whisper transcription worker", "voice")

    def _transcription_is_current(self, generation: int) -> bool:
        return (
            not self._should_stop
            and not self.capture_paused
            and generation == self._capture_generation
        )

    def _run_transcription_worker(self) -> None:
        while True:
            job = self._transcription_jobs_q.get()
            if job is None:
                return
            if not self._transcription_is_current(job.capture_generation):
                continue
            decode_started = time.monotonic()
            try:
                text, language, low_confidence_events = self._transcribe_audio(job.audio)
            except Exception as exc:
                debug_log(f"transcription worker error: {exc}", "voice")
                text, language, low_confidence_events = "", None, ()
            if not self._transcription_is_current(job.capture_generation):
                continue
            if text or low_confidence_events:
                self._report_transcription_performance(
                    len(job.audio) / self._samplerate, time.monotonic() - decode_started,
                )
            result = _TranscriptionResult(
                text=text, language=language, low_confidence_events=low_confidence_events,
                start_time=job.start_time, end_time=job.end_time, energy=job.energy,
                capture_generation=job.capture_generation,
                captured_during_tts=job.captured_during_tts,
                captured_tts_start_time=job.captured_tts_start_time,
            )
            while self._transcription_is_current(job.capture_generation):
                try:
                    self._transcription_results_q.put(result, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def _report_transcription_performance(self, audio_seconds: float, decode_seconds: float) -> None:
        """Warn once when several usable speech samples decode slower than real time."""
        if self._slow_transcription_warned:
            return
        if audio_seconds < 1.0:
            self._slow_transcription_streak = 0
            return
        slow = decode_seconds > audio_seconds and decode_seconds >= 2.0
        self._slow_transcription_streak = self._slow_transcription_streak + 1 if slow else 0
        debug_log(
            f"Whisper timing: audio={audio_seconds:.2f}s, decode={decode_seconds:.2f}s, "
            f"model={self._whisper_model_name}", "voice",
        )
        if self._slow_transcription_streak < 3:
            return
        self._slow_transcription_warned = True
        model_name = self._whisper_model_name
        english_only = model_name.endswith(".en")
        base_name = model_name.removesuffix(".en")
        smaller = {"base": "tiny", "small": "base", "medium": "small",
                   "large": "small", "large-v1": "small", "large-v2": "small",
                   "large-v3": "small", "large-v3-turbo": "small"}.get(base_name)
        print("  🐢 Whisper speech recognition is slower than real time on this machine.", flush=True)
        if smaller:
            recommendation = smaller + (".en" if english_only else "")
            print(
                f"     💡 Choose a smaller model such as '{recommendation}' in the Setup Wizard "
                "or Whisper settings for faster responses (accuracy may be lower).", flush=True,
            )
        else:
            print(
                "     💡 Check other running applications and whether an accelerated "
                "speech backend is available for your hardware.", flush=True,
            )

    def _finish_transcription_worker(self) -> None:
        worker = self._transcription_worker_thread
        if worker is None:
            return
        self._should_stop = True
        while True:
            try:
                self._transcription_jobs_q.get_nowait()
            except queue.Empty:
                break
        self._transcription_jobs_q.put_nowait(None)
        worker.join(timeout=0.5)
        self._transcription_worker_thread = None
        while True:
            try:
                self._transcription_results_q.get_nowait()
            except queue.Empty:
                break
        if worker.is_alive():
            debug_log("Whisper transcription still finishing after listener shutdown", "voice")
        else:
            debug_log("finished queued Whisper transcription work", "voice")

    def _handle_transcription_result(self, result: _TranscriptionResult) -> None:
        if not self._transcription_is_current(result.capture_generation):
            return
        self.apply_capture_pause_reset()
        for event in result.low_confidence_events:
            if not self._transcription_is_current(result.capture_generation):
                return
            self._emit_low_confidence(event)
        if not self._transcription_is_current(result.capture_generation):
            return
        text = result.text
        if not text or not text.strip():
            self.state_manager.check_hot_window_expiry(self.cfg.voice_debug)
            return

        separator = "" if self._first_utterance else f"\n{'─' * 50}"
        self._first_utterance = False
        print(f"{separator}\n📝 Heard: \"{text}\"", flush=True)

        if self._is_repetitive_hallucination(text):
            debug_log(f"rejected repetitive hallucination: '{text[:80]}...'", "voice")
            self.state_manager.check_hot_window_expiry(self.cfg.voice_debug)
            return

        self._transcript_buffer.add(
            text=text,
            start_time=result.start_time,
            end_time=result.end_time,
            energy=result.energy,
            is_during_tts=result.captured_during_tts,
        )
        self._process_transcript(
            text, result.energy, result.start_time, result.end_time,
            language=result.language, generation=result.capture_generation,
            captured_during_tts=result.captured_during_tts,
            captured_tts_start_time=result.captured_tts_start_time,
        )

    def _audio_frames(self, buf):
        """Keep native-rate frame boundaries across arbitrary callback block sizes."""
        if self._input_health_generation != self._capture_generation:
            self._reset_audio_health()
        mono = mono_capture(buf)
        self._input_levels.observe(buf, mono)
        if self._pending_audio is not None:
            mono = np.concatenate((self._pending_audio, mono))
        count = len(mono) // self._frame_samples
        end = count * self._frame_samples
        self._pending_audio = mono[end:].copy()
        self._audio_frames_seen += count
        return [mono[start:start + self._frame_samples] for start in range(0, end, self._frame_samples)]

    def _on_audio(self, indata, frames, time_info, status):
        """Audio callback from sounddevice."""
        try:
            generation = self._audio_generation
            playback = self._active_playback if self._shush_detector is not None else None
            self._last_audio_callback = time.monotonic()
            self._callback_count += 1
            sequence = self._callback_count
            if status:
                self._callback_status = str(status)
            if self._should_stop or self.capture_paused:
                return
            chunk = (indata.copy() if hasattr(indata, "copy") else indata)
            try:
                self._audio_q.put_nowait(_CapturedAudio(chunk, generation, playback, sequence))
            except queue.Full:
                self._audio_dropped += 1
        except Exception as exc:
            self._audio_callback_error = str(exc)

    def _determine_whisper_backend(self) -> str:
        """Determine which Whisper backend to use based on config and availability."""
        backend_pref = getattr(self.cfg, "whisper_backend", "auto")

        if backend_pref == "mlx":
            if MLX_WHISPER_AVAILABLE:
                return "mlx"
            debug_log("MLX Whisper requested but not available, falling back to faster-whisper", "voice")
            return "faster-whisper"

        if backend_pref == "faster-whisper":
            return "faster-whisper"

        # Auto mode: prefer MLX on Apple Silicon
        if MLX_WHISPER_AVAILABLE and _is_apple_silicon():
            return "mlx"

        return "faster-whisper"

    def _apply_whisper_load_success(
        self, model_name: str, try_device: str, try_compute: str,
        device: str, compute: str, cpu_threads: int,
        context: str = "",
    ) -> str:
        """Record state and print diagnostics after a successful Whisper model load.

        Returns the resolved device string.
        """
        ct2_model = getattr(self.model, "model", None)
        resolved_device = str(getattr(ct2_model, "device", try_device)).lower()
        debug_log(
            f"faster-whisper initialised{context}: name={model_name}, "
            f"device={resolved_device}, compute={try_compute}, "
            f"cpu_threads={cpu_threads}",
            "voice",
        )
        self._whisper_device = resolved_device
        self._whisper_model_name = model_name

        if try_device != device and device in ("auto", "cuda"):
            print("     ⚠️  CUDA not available, using CPU (this may be slower)", flush=True)
            print("     💡 Tip: Install NVIDIA CUDA toolkit for faster speech recognition", flush=True)
        if try_compute != compute:
            print(f"     ⚠️  Using '{try_compute}' compute type ('{compute}' not supported)", flush=True)
        if resolved_device == "cpu":
            print(f"     ⚡ CPU mode: using {cpu_threads} threads with optimised decoding", flush=True)

        suffix = f" ({context})" if context else ""
        print(f"     🎤 Whisper '{model_name}' loaded on {resolved_device}{suffix}", flush=True)
        if self._stt_manager is not None:
            self._stt_manager.register_listener_whisper(
                self.model, self._whisper_backend, self._whisper_device,
                self._mlx_model_repo,
            )
        return resolved_device

    def _report_llm_warmup(self) -> None:
        """Describe model probes without claiming full role requests were tested."""
        results = self._llm_warmup_results
        groups = {}
        for key, label in (('chat', 'chat'), ('judge', 'intent judge'), ('router', 'tool router')):
            if key in results:
                groups.setdefault(results[key], []).append(label)
        for (name, ok), roles in groups.items():
            status = 'passed' if ok else 'failed'
            icon = '🔥' if ok else '⚠️'
            print(f"     {icon} Model '{name}': warmup probe {status} (used by {', '.join(roles)})", flush=True)
        if groups:
            print("     ℹ️ Warmup checks model loading, not full requests or their timeouts.", flush=True)
        if 'judge' in results:
            timeout = float(getattr(self.cfg, 'intent_judge_timeout_sec', 6.0))
            print(f"     🧠 Intent detection: {timeout:g}s timeout (full intent request not tested)", flush=True)
        if 'embed' in results:
            name, ok = results['embed']
            if ok:
                print(f"     📐 Embedding probe passed: '{name}'", flush=True)
            else:
                print(f"     ⚠️ Embedding probe failed: '{name}'. Check model availability and embedding settings.", flush=True)

    def _start_llm_warmup(self) -> list[threading.Thread]:
        """Pre-load chat and intent judge models via the active backend.

        Warmup goes through ``warm_up_chat_model`` → ``LLMBackend.warm_up``,
        so it pages models into Ollama's resident memory on the Ollama path
        and sends a minimal inference to load the model on an OpenAI-
        compatible server. Starts daemon threads concurrently so
        warmup overlaps with Whisper initialisation. When both models point
        at the same model, a single warmup covers both.

        Results land in ``self._llm_warmup_results`` keyed by role. The
        caller joins the returned threads with a shared deadline before
        reporting the probe outcomes and announcing "Listening!". Full
        role-specific requests and their deadlines are not exercised.
        """
        self._llm_warmup_results: dict[str, tuple[str, bool]] = {}

        if _is_low_power_mode_enabled(self.cfg):
            print("     🌱 Low power mode: LLM warmup skipped", flush=True)
            debug_log("low power mode enabled: skipping LLM warmup", "voice")
            return []

        chat_model = str(getattr(self.cfg, "llm_chat_model", "") or "").strip()
        # Cap warmup at 60s total: the join budget is hardcoded at 60s (see
        # warmup-join logic below), so a longer per-thread timeout would
        # leave daemon threads running after the deadline.
        chat_timeout = min(
            max(float(getattr(self.cfg, "llm_tools_timeout_sec", 8.0)), 60.0),
            60.0,
        )
        judge = self._intent_judge
        judge_model = judge.config.model if judge is not None else ""
        shared_judge = bool(chat_model) and judge_model == chat_model

        # Tool router — only warmed when the LLM selection strategy is active
        # AND it points at a model distinct from chat/judge. Routing runs on
        # the fast tier; resolving through the same tier helper the reply
        # engine uses keeps warmup targeting whatever the engine will actually
        # call. Skipping warmup for non-LLM strategies avoids loading a model
        # that won't be used this session.
        strategy = str(getattr(self.cfg, "tool_selection_strategy", "") or "").lower()
        from ..llm import resolve_model, Tier
        router_model_effective = resolve_model(self.cfg, Tier.FAST)
        router_model = router_model_effective if strategy == "llm" else ""
        shared_router = bool(router_model) and router_model in {chat_model, judge_model}

        embed_model = str(getattr(self.cfg, "embedding_model", "") or "").strip()

        threads: list[threading.Thread] = []

        if chat_model:
            def _warm_chat() -> None:
                ok = warm_up_chat_model(self.cfg, chat_model, timeout=chat_timeout)
                self._llm_warmup_results["chat"] = (chat_model, ok)
                # When chat and judge share a model, one warmup covers both.
                if shared_judge:
                    self._llm_warmup_results["judge"] = (chat_model, ok)
                # Router reusing chat_model is already covered.
                if router_model and router_model == chat_model:
                    self._llm_warmup_results["router"] = (chat_model, ok)

            threads.append(threading.Thread(target=_warm_chat, daemon=True, name="warmup-chat"))

        if judge is not None and not shared_judge:
            def _warm_judge() -> None:
                ok = judge.warm_up()
                self._llm_warmup_results["judge"] = (judge_model, ok)
                if router_model and router_model == judge_model:
                    self._llm_warmup_results["router"] = (judge_model, ok)

            threads.append(threading.Thread(target=_warm_judge, daemon=True, name="warmup-judge"))

        if router_model and not shared_router:
            def _warm_router() -> None:
                ok = warm_up_chat_model(self.cfg, router_model, timeout=chat_timeout)
                self._llm_warmup_results["router"] = (router_model, ok)

            threads.append(threading.Thread(target=_warm_router, daemon=True, name="warmup-router"))

        # Chat success cannot establish support for the embeddings endpoint,
        # even when both settings happen to name the same model.
        if embed_model:
            def _warm_embed() -> None:
                try:
                    backend = get_embedding_backend(self.cfg)
                    # Use embed() rather than warm_up() because embedding-only
                    # models (e.g. nomic-embed-text, modernbert) are not served
                    # on the chat endpoint — warm_up() sends a chat completion
                    # which would fail for those models. A single-token embedding
                    # request forces the runtime to load the model the same way.
                    # Use the embed method's own default timeout (15s) rather than
                    # the full chat_timeout (60s) since this probe is sub-second.
                    embed_timeout = min(chat_timeout, 15.0)
                    result = backend.embed("ping", embed_model, timeout_sec=embed_timeout)
                    ok = result is not None
                except Exception as exc:
                    debug_log(f"embed warmup failed: {exc}", "voice")
                    ok = False
                self._llm_warmup_results["embed"] = (embed_model, ok)

            threads.append(threading.Thread(target=_warm_embed, daemon=True, name="warmup-embed"))

        for t in threads:
            t.start()

        debug_log(
            f"LLM warmup started (chat={chat_model or 'n/a'}, "
            f"judge={judge_model or 'n/a'}, router={router_model or 'n/a'}, "
            f"embed={embed_model or 'n/a'}, "
            f"shared_judge={shared_judge}, shared_router={shared_router})",
            "voice",
        )
        return threads

    def _weather_example(self, wake_title: str) -> str:
        """Return the weather query example for the startup banner.

        Shows the plain form when a location source is configured, or the
        [your city] placeholder form so the user knows to supply a city.
        """
        location_enabled = getattr(self.cfg, "location_enabled", True)
        location_auto_detect = getattr(self.cfg, "location_auto_detect", True)
        location_ip_address = getattr(self.cfg, "location_ip_address", None)
        location_known = (
            location_enabled
            and (location_auto_detect or bool(location_ip_address))
            and is_location_available()
        )
        if location_known:
            return f"\"How's the weather, {wake_title}?\""
        return f"\"How's the weather in [your city], {wake_title}?\""

    def run(self) -> None:
        """Run capture and release Whisper work on every exit path."""
        try:
            self._run()
        finally:
            self.stop()
            self._finish_audio_worker()
            if self._transcription_worker_thread is not None:
                self._finish_transcription_worker()

    def _run(self) -> None:
        """Main voice listening loop."""
        if np is None:
            debug_log("audio processing not available", "voice")
            print("  ❌ Voice listening unavailable because audio processing could not load.", flush=True)
            return
        if sd is None:
            debug_log("sounddevice not available", "voice")
            print("  ❌ Audio system not available - sounddevice failed to load", flush=True)
            return

        # Verify PortAudio is working by querying devices (catches Windows DLL issues)
        try:
            devices = sd.query_devices()
            input_devices = [d for d in devices if d.get('max_input_channels', 0) > 0]
            debug_log(f"PortAudio initialised: {len(input_devices)} input device(s) found", "voice")
            if not input_devices:
                print("  ❌ No microphone found.", flush=True)
                print("     💡 Connect a microphone and check the selected input in Jarvis Settings.",
                      flush=True)
                return
        except Exception as e:
            debug_log(f"PortAudio device query failed: {e}", "voice")
            print(f"  ❌ Audio system error: {e}", flush=True)
            print("     PortAudio may not be properly installed", flush=True)
            if sys.platform == 'linux':
                print("     On Linux, ensure PortAudio is installed: sudo apt install libportaudio2", flush=True)
            return

        # Resolve the same input for the permission probe and continuous capture.
        try:
            stream_kwargs = resolve_input_device(sd, self.cfg.voice_device, devices)
        except ValueError as exc:
            print(f'  ❌ {exc}', flush=True)
            debug_log(f'microphone selection failed: {exc}', 'voice')
            return

        # Windows 11: Test microphone permission by attempting a brief recording
        # This catches privacy settings that silently block audio access.
        # A 5-second timeout prevents indefinite hangs when Windows blocks
        # the audio device at the system level without raising an error.
        # Uses InputStream (not sd.rec) so the stream can be explicitly closed
        # on timeout, avoiding resource leaks that could block later audio init.
        if sys.platform == 'win32':
            try:
                print("  🔐 Checking microphone permission...", flush=True)
                mic_ok = threading.Event()
                mic_error: list = [None]

                def _mic_check():
                    # Deliberately NOT under portaudio_lock: this probe's
                    # open/start can hang indefinitely when Windows blocks
                    # mic access at the system level (that is what the 5s
                    # timeout below is for), and hanging while holding the
                    # process-wide lock would freeze every other audio user
                    # (listener, dictation, TTS). The probe runs once at
                    # startup before the listener's main stream opens, so
                    # the residual open/open race is minimal; the quick
                    # stop/close after a successful start stays guarded.
                    stream = None
                    try:
                        stream, _, _ = open_input_stream(
                            sd, self._samplerate, 100, stream_kwargs, serialise=False,
                        )
                        stream.start()
                        time.sleep(0.15)
                        with portaudio_lock:
                            stream.stop()
                            stream.close()
                        stream = None
                        mic_ok.set()
                    except Exception as exc:
                        mic_error[0] = exc
                        if stream is not None:
                            try:
                                with portaudio_lock:
                                    stream.close()
                            except Exception:
                                pass

                check_thread = threading.Thread(target=_mic_check, daemon=True)
                check_thread.start()
                check_thread.join(timeout=5.0)

                if check_thread.is_alive():
                    # Do NOT abort/close the stream from this thread: the
                    # check thread may still be blocked inside start()/stop()
                    # on it, and closing a stream under another thread's feet
                    # is a native use-after-free that aborts the whole app on
                    # Windows (#401). Abandon it — the daemon check thread
                    # will finish the stop/close itself if it ever unblocks.
                    debug_log("microphone permission check timed out after 5s", "voice")
                    print("  ⚠️  Microphone permission check timed out", flush=True)
                    print("     This may indicate Windows is blocking microphone access.", flush=True)
                    print("     Continuing anyway — voice input may not work.", flush=True)
                elif mic_error[0] is not None:
                    e = mic_error[0]
                    error_str = str(e).lower()
                    print(f"  ❌ Microphone permission check failed: {e}", flush=True)
                    if "unapproved" in error_str or "denied" in error_str or "access" in error_str or "-9999" in str(e):
                        print("", flush=True)
                        print("  ┌─────────────────────────────────────────────────────────┐", flush=True)
                        print("  │  🔒 MICROPHONE ACCESS BLOCKED BY WINDOWS               │", flush=True)
                        print("  │                                                         │", flush=True)
                        print("  │  To fix this:                                          │", flush=True)
                        print("  │  1. Open Windows Settings                              │", flush=True)
                        print("  │  2. Go to Privacy & security → Microphone              │", flush=True)
                        print("  │  3. Turn ON 'Microphone access'                        │", flush=True)
                        print("  │  4. Turn ON 'Let apps access your microphone'          │", flush=True)
                        print("  │  5. Turn ON 'Let desktop apps access your microphone'  │", flush=True)
                        print("  │                                                         │", flush=True)
                        print("  │  Then restart Jarvis.                                  │", flush=True)
                        print("  └─────────────────────────────────────────────────────────┘", flush=True)
                        print("", flush=True)
                    return
                elif mic_ok.is_set():
                    print("  ✅ Microphone stream startup OK (signal levels checked after capture starts)", flush=True)
                else:
                    print("  ⚠️  Microphone returned empty audio", flush=True)
            except Exception as e:
                debug_log(f"microphone permission check error: {e}", "voice")
                print(f"  ⚠️  Microphone check error: {e}", flush=True)

        # Kick off LLM warmups in parallel with Whisper load so the first
        # user engagement doesn't pay cold-load cost on either model. All
        # warmup output (Whisper + LLMs) is indented under this header to
        # visually group the phase.
        print("  🔥 Warming up models...", flush=True)
        self._llm_warmup_started_at = time.time()
        self._llm_warmup_threads = self._start_llm_warmup()

        if self._stt_engine == "whisper":
            # Determine and initialise Whisper backend
            self._whisper_backend = self._determine_whisper_backend()
            model_name = getattr(self.cfg, "whisper_model", "small")

            # Validate large-v3-turbo support for faster-whisper backend
            if model_name == "large-v3-turbo" and self._whisper_backend != "mlx":
                if not whisper_capabilities.is_faster_whisper_turbo_supported():
                    debug_log(
                        "faster-whisper does not support large-v3-turbo, "
                        "falling back to medium", "voice",
                    )
                    print(
                        "  ⚠️  large-v3-turbo is not supported by the installed Whisper engine, "
                        "using medium instead. Change the model in Whisper settings "
                        "or rerun the Setup Wizard.", flush=True,
                    )
                    model_name = "medium"

            if self._whisper_backend == "mlx":
                if not MLX_WHISPER_AVAILABLE:
                    debug_log("MLX Whisper not available", "voice")
                    print("  ❌ MLX Whisper not available. Install with: pip install mlx-whisper", flush=True)
                    return

                self._mlx_model_repo = _get_mlx_model_repo(model_name)
                print(f"🎤 Preparing Whisper '{model_name}' (Apple Silicon GPU)...", flush=True)

                max_retries = 4
                for attempt in range(max_retries + 1):
                    try:
                        from .model_download import prepare_mlx_model
                        # Use the same local path for warmup and subsequent transcriptions
                        # so mlx-whisper reuses its in-memory model cache.
                        self._mlx_model_repo = prepare_mlx_model(_get_mlx_model_repo(model_name))
                        # Pre-load the model by doing a warmup transcription.
                        # Use low-amplitude noise (not silence) so the decoder actually runs —
                        # silent audio trips the no-speech short-circuit and leaves the decode
                        # path cold, so the first real utterance still pays the full cost.
                        if np is not None:
                            rng = np.random.default_rng(0)
                            warmup_audio = rng.standard_normal(self._samplerate).astype(np.float32) * 0.01
                            _ = mlx_whisper.transcribe(
                                warmup_audio,
                                path_or_hf_repo=self._mlx_model_repo,
                                language="de",
                            )
                            debug_log(f"MLX Whisper model pre-loaded: repo={self._mlx_model_repo}", "voice")

                        if self._stt_manager is not None:
                            self._stt_manager.register_listener_whisper(
                                None, "mlx", "cpu", self._mlx_model_repo,
                            )
                        print(f"     🎤 MLX Whisper '{model_name}' ready (Apple Silicon GPU)", flush=True)
                        break
                    except Exception as e:
                        error_str = str(e).lower()
                        is_rate_limited = (
                            any(x in error_str for x in ["429", "too many requests", "rate limit"])
                            or getattr(getattr(e, "response", None), "status_code", None) == 429
                        )
                        if is_rate_limited and attempt < max_retries:
                            wait = 2 ** (attempt + 1)
                            debug_log(f"rate limited loading MLX Whisper (attempt {attempt + 1}): {e}", "voice")
                            print(f"  ⏳ Rate limited by HuggingFace, retrying in {wait}s ({attempt + 1}/{max_retries})...", flush=True)
                            time.sleep(wait)
                            continue
                        debug_log(f"failed to initialise MLX Whisper: {e}", "voice")
                        print(f"  ❌ Failed to initialise MLX Whisper: {e}", flush=True)
                        if is_rate_limited:
                            print("  💡 HuggingFace is rate limiting downloads. Please wait a few minutes and restart.", flush=True)
                        return
            else:
                # faster-whisper backend
                if not FASTER_WHISPER_AVAILABLE:
                    debug_log("faster-whisper not available", "voice")
                    print("  ❌ faster-whisper not available. Install with: pip install faster-whisper", flush=True)
                    return

                device = getattr(self.cfg, "whisper_device", "auto")
                compute = getattr(self.cfg, "whisper_compute_type", "int8")

                # On Windows, probe for CUDA runtime libraries before trying to
                # use them. faster-whisper/CTranslate2 lazily loads cuBLAS and
                # cuDNN during transcription, so without this check a model
                # that loaded fine on cuda will crash on the first audio chunk.
                resolved_device, missing_libs = _probe_windows_cuda_libraries(device)
                if missing_libs:
                    _print_cuda_unavailable_hint(missing_libs)
                device = resolved_device

                # Build list of (device, compute_type) combinations to try
                # This handles both compute type fallbacks and CUDA -> CPU fallbacks
                configs_to_try = []

                # Start with preferred config
                compute_types = [compute]
                if compute == "int8":
                    compute_types.extend(["float16", "float32"])
                elif compute == "float16":
                    compute_types.append("float32")

                # Add preferred device with all compute types
                for ct in compute_types:
                    configs_to_try.append((device, ct))

                # If device is "auto" or "cuda", add CPU fallback configs
                # This handles Windows without CUDA libraries
                if device in ("auto", "cuda"):
                    for ct in compute_types:
                        configs_to_try.append(("cpu", ct))

                last_error = None
                cache_recovery_attempted = False
                used_device = device
                used_compute = compute
                for try_device, try_compute in configs_to_try:
                    try:
                        cpu_threads = (_whisper_cpu_threads(self.cfg) if try_device in ("cpu", "auto") else 0)
                        self.model = _load_faster_whisper_model(
                            model_name, device=try_device, compute_type=try_compute,
                            cpu_threads=cpu_threads,
                        )
                        self._apply_whisper_load_success(
                            model_name, try_device, try_compute,
                            device, compute, cpu_threads,
                        )
                        used_device = try_device
                        used_compute = try_compute
                        last_error = None
                        break
                    except _WhisperModelMemoryError:
                        return
                    except Exception as e:
                        last_error = e
                        error_str = str(e).lower()

                        # Check if this is a CUDA/GPU-related error that we should fall back from
                        is_cuda_error = any(x in error_str for x in [
                            "cuda", "cublas", "cudnn", "gpu", "nvidia",
                            ".dll is not found", "library", "ctypes"
                        ])
                        is_compute_error = any(x in error_str for x in [
                            "compute type", "int8", "float16"
                        ])

                        is_corrupted_cache = "unable to open file" in error_str
                        if not is_corrupted_cache and (is_cuda_error or is_compute_error):
                            debug_log(f"config ({try_device}, {try_compute}) failed, trying fallback: {e}", "voice")
                            continue

                        if is_corrupted_cache:
                            if cache_recovery_attempted:
                                debug_log("cache recovery already attempted; retaining cache for device fallback", "voice")
                                continue
                            cache_recovery_attempted = True
                            debug_log(f"detected corrupted Whisper model cache: {e}", "voice")
                            print("  ⚠️  Whisper model cache appears corrupted, attempting recovery...", flush=True)

                            cache_cleared = _clear_corrupted_whisper_cache(str(e))
                            if cache_cleared:
                                try:
                                    print(f"     🎤 Re-downloading Whisper '{model_name}'...", flush=True)
                                    self.model = _load_faster_whisper_model(
                                        model_name, device=try_device, compute_type=try_compute,
                                        cpu_threads=cpu_threads,
                                    )
                                    self._apply_whisper_load_success(
                                        model_name, try_device, try_compute,
                                        device, compute, cpu_threads,
                                        context="recovered",
                                    )
                                    used_device = try_device
                                    used_compute = try_compute
                                    last_error = None
                                    break
                                except _WhisperModelMemoryError:
                                    return
                                except Exception as retry_e:
                                    last_error = retry_e
                                    debug_log(f"retry after cache clear also failed: {retry_e}", "voice")
                                    print(f"  ❌ Failed to load Whisper model after cache recovery: {retry_e}", flush=True)
                                    print("  💡 Try manually deleting the Whisper model cache directory and restarting", flush=True)
                                    if (isinstance(retry_e, ModelDownloadError)
                                            and retry_e.category not in ('rate_limit', 'incomplete_download')):
                                        return
                                    debug_log("trying next device/compute fallback config", "voice")
                                    continue
                            else:
                                debug_log("could not clear corrupted cache automatically", "voice")
                                print(f"  ❌ Failed to load Whisper model: {e}", flush=True)
                                print("  💡 Try manually deleting the Whisper model cache directory and restarting", flush=True)
                                continue
                        # Check for rate limiting (HTTP 429) — check string and response status code
                        # (HfHubHTTPError may carry the status on .response without "429" in str(e))
                        is_rate_limited = (
                            (isinstance(e, ModelDownloadError) and e.category == 'rate_limit')
                            or any(x in error_str for x in ["429", "too many requests", "rate limit"])
                            or getattr(getattr(e, "response", None), "status_code", None) == 429
                        )

                        incomplete_download = (
                            isinstance(e, ModelDownloadError)
                            and e.category == 'incomplete_download'
                        )
                        if is_rate_limited or incomplete_download:
                            _max_retries = 4
                            _backoff = 2
                            retry_reason = ('Rate limited by HuggingFace' if is_rate_limited
                                            else 'Whisper download is incomplete')
                            debug_log(f"retryable Whisper preparation failure: {e}", "voice")
                            retry_succeeded = False
                            for retry_num in range(1, _max_retries + 1):
                                wait = _backoff ** retry_num
                                print(f"  ⏳ {retry_reason}, retrying in {wait}s ({retry_num}/{_max_retries})...", flush=True)
                                time.sleep(wait)
                                try:
                                    self.model = _load_faster_whisper_model(
                                        model_name, device=try_device, compute_type=try_compute,
                                        cpu_threads=cpu_threads,
                                    )
                                    self._apply_whisper_load_success(
                                        model_name, try_device, try_compute,
                                        device, compute, cpu_threads,
                                        context="download retry",
                                    )
                                    used_device = try_device
                                    used_compute = try_compute
                                    last_error = None
                                    retry_succeeded = True
                                    break
                                except _WhisperModelMemoryError:
                                    return
                                except Exception as retry_e:
                                    debug_log(f"download retry {retry_num} failed: {retry_e}", "voice")
                                    last_error = retry_e
                                    if (isinstance(retry_e, ModelDownloadError)
                                            and retry_e.category not in ('rate_limit', 'incomplete_download')):
                                        print(f"  ❌ Failed to prepare Whisper model: {retry_e}", flush=True)
                                        return
                            if retry_succeeded:
                                break
                            debug_log(f"gave up after {_max_retries} download retries", "voice")
                            print(f"  ❌ Failed to load Whisper model after {_max_retries} retries: {last_error}", flush=True)
                            if is_rate_limited:
                                print("  💡 HuggingFace is rate limiting downloads. Please wait a few minutes and restart.", flush=True)
                            else:
                                print("  💡 Check connectivity and free disk space, then restart to resume the download.", flush=True)
                            return
                        else:
                            # For other errors (model not found, etc.), don't try fallbacks
                            debug_log(f"failed to initialise faster-whisper: {e}", "voice")
                            print(f"  ❌ Failed to load Whisper model: {e}", flush=True)
                            return

                if last_error is not None:
                    debug_log(f"failed to initialise faster-whisper with any config: {last_error}", "voice")
                    print(f"  ❌ Failed to load Whisper model: {last_error}", flush=True)
                    return

                # Warm up faster-whisper so the first real utterance doesn't pay
                # the cold-decode cost. Use low-amplitude noise rather than pure
                # silence — silence trips faster-whisper's no-speech short-circuit
                # and the decoder never actually runs. Mirror the real transcribe
                # parameters so beam search, language detection, and the timestamp
                # path are all exercised here instead of on the user's first word.
                if np is not None and self.model is not None:
                    try:
                        rng = np.random.default_rng(0)
                        warmup_audio = rng.standard_normal(self._samplerate).astype(np.float32) * 0.01
                        self._decode_faster_whisper(warmup_audio)
                        debug_log("faster-whisper warmup transcription complete", "voice")
                    except Exception as e:
                        debug_log(f"faster-whisper warmup failed: {e}", "voice")
        else:
            print("  🎤 STT: Home Assistant Vosk (Wyoming " + str(getattr(self.cfg, "vosk_wyoming_host", "")) + ":" + str(getattr(self.cfg, "vosk_wyoming_port", "")) + ")", flush=True)
            if self._stt_manager is not None:
                self._vosk = self._stt_manager.get_vosk(self.cfg)
                self._stt_manager.register_vosk(self._vosk)
            else:
                self._vosk = VoskSTT(self.cfg)
            checker = getattr(self._vosk, "check_connection", None)
            if callable(checker):
                try:
                    healthy = checker(
                        timeout=min(2.0, max(0.5, float(getattr(self.cfg, "vosk_timeout_sec", 10.0))))
                    )
                except Exception as exc:
                    healthy = False
                    debug_log(f"Vosk startup health check failed: {type(exc).__name__}", "voice")
                self._vosk_available = bool(healthy)
                if not healthy:
                    print("  ⚠️ Vosk connection check failed; PTT/wake word will report errors (no Whisper fallback)", flush=True)
                    debug_log("Vosk startup health check failed", "voice")
            else:
                self._vosk_available = True
            self._whisper_backend = None
            debug_log("STT engine: Home Assistant Vosk", "voice")

        # Wait for LLM probes before announcing "Listening!". A single
        # 60s budget is shared across
        # all warmup threads so a slow/down Ollama can't block us from
        # listening — we'll just pay the cold-load cost on demand.
        warmup_threads = getattr(self, "_llm_warmup_threads", [])
        if warmup_threads:
            budget = 60.0
            deadline = getattr(self, "_llm_warmup_started_at", time.time()) + budget
            for t in warmup_threads:
                remaining = max(0.0, deadline - time.time())
                t.join(timeout=remaining)

            still_warming = any(t.is_alive() for t in warmup_threads)
            self._report_llm_warmup()

            if still_warming:
                debug_log("LLM warmup still running after 60s — continuing without", "voice")
                print("     ⏳ Some model probes are still running; continuing startup.", flush=True)

        # Audio parameters
        frame_ms = int(getattr(self.cfg, "vad_frame_ms", 20))
        if frame_ms not in (10, 20, 30):
            debug_log(f"Unsupported VAD frame duration {frame_ms}; using 20 ms", "voice")
            frame_ms = 20
        self._frame_samples = max(1, int(self._samplerate * frame_ms / 1000))
        debug_log(f"audio params: sample_rate={self._samplerate}, frame_ms={frame_ms}, frame_samples={self._frame_samples}", "voice")
        debug_log(f"VAD: enabled={bool(self._vad is not None)}, aggressiveness={getattr(self.cfg, 'vad_aggressiveness', 2)}", "voice")

        # Audio device setup
        if self.cfg.voice_debug:
            debug_log("available input devices:", "voice")
            try:
                for idx, dev in enumerate(sd.query_devices()):
                    try:
                        max_in = int(dev.get("max_input_channels", 0))
                    except Exception:
                        max_in = 0
                    if max_in > 0:
                        name = dev.get("name")
                        rate = dev.get("default_samplerate")
                        debug_log(f"  [{idx}] {name} (channels={max_in}, default_sr={rate})", "voice")
            except Exception:
                pass

        # Log the resolved input used by both capture phases.
        try:
            dev = sd.query_devices(stream_kwargs["device"])
            device_name = input_device_label(sd, dev)
            debug_log(f"using input device: {device_name} (index {stream_kwargs['device']})", "voice")
            print(f"  🎤 Using audio device: {device_name} (index {stream_kwargs['device']})", flush=True)
        except Exception:
            pass

        # In exclusive PTT mode do not open the microphone or print the
        # wake-word prompt at all. The daemon can switch back to Wake Word
        # later, which releases the wait below.
        if self._speech_mode == "push_to_talk":
            print("  🎙️ PTT mode: wake word disabled, microphone stays closed", flush=True)
            debug_log("VoiceListener: PTT mode, waiting before opening mic", "voice")
            try:
                from jarvis.activity import JarvisState, get_jarvis_state
                get_jarvis_state().set_state(JarvisState.IDLE)
            except Exception:
                pass
            while not self._wake_mode_event.is_set() and not self._should_stop:
                time.sleep(0.1)
            if self._should_stop:
                return
            self._speech_mode = "wake_word"

        self._stream_samplerate = self._samplerate
        open_error = None
        try:
            stream, self._stream_samplerate, channels = open_input_stream(
                sd, self._samplerate, frame_ms, stream_kwargs, callback=self._on_audio,
            )
            self._frame_samples = max(1, int(self._stream_samplerate * frame_ms / 1000))
            print(f"  🎤 Capture format: {self._stream_samplerate} Hz, {channels} input channel(s)", flush=True)
            if self._stream_samplerate != self._samplerate or channels != 1:
                print(f"  🎤 Using {self._stream_samplerate} Hz, {channels} input channel(s); "
                      "converting to mono and resampling for speech recognition", flush=True)
        except Exception as e:
            open_error = e

        if open_error is not None:
            error_msg = str(open_error).lower()
            debug_log(f"failed to open input stream: {open_error}", "voice")

            # Provide helpful error messages for common issues
            if "access" in error_msg or "permission" in error_msg:
                print(f"  ❌ Microphone access denied. Please check: {_get_mic_permission_hint()}", flush=True)
            elif "device" in error_msg and ("use" in error_msg or "busy" in error_msg):
                print("  ❌ Microphone is being used by another application", flush=True)
            elif "device" in error_msg:
                print(f"  ❌ Failed to open microphone: {open_error}", flush=True)
                print("     Try selecting a different audio device in settings", flush=True)
            else:
                print(f"  ❌ Failed to start audio recording: {open_error}", flush=True)
            return

        self._pending_audio = None
        self._callback_count = 0
        self._reset_audio_health()
        debug_log(f"Capture stream: {self._stream_samplerate} Hz, {self._frame_samples} samples per {frame_ms} ms frame", "voice")
        # Main audio processing loop
        with _serialised_stream(stream):
            # Verify stream is actually recording (helps catch permission issues)
            if not stream.active:
                try:
                    with portaudio_lock:
                        stream.start()
                except Exception as e:
                    error_msg = str(e).lower()
                    debug_log(f"failed to start audio stream: {e}", "voice")
                    if "access" in error_msg or "permission" in error_msg:
                        print(f"  ❌ Microphone access denied. Please check: {_get_mic_permission_hint()}", flush=True)
                    else:
                        print(f"  ❌ Failed to start recording: {e}", flush=True)
                    return

            self._start_transcription_worker()

            # Show ready message only after stream is confirmed active
            wake_word = getattr(self.cfg, "wake_word", "jarvis").lower()
            wake_title = wake_word.title()
            print(f"\n{'─' * 50}\n🎙️  Listening! Try:", flush=True)
            print(f"      {self._weather_example(wake_title)}", flush=True)
            print(f"      \"I just ate a Big Mac, {wake_title}.\"", flush=True)
            print(f"      \"What are you thinking, {wake_title}?\"", flush=True)
            print(f"      \"What do you know about me, {wake_title}?\"", flush=True)

            # Small-model disclaimer: SMALL models can't infer your intent
            # from vague prompts, but they can still execute complex flows
            # if you spell out the steps. Assume the model is dumb and lay
            # things out for it. Classification lives in model_variants so
            # it stays in sync when supported models change.
            from ..reply.prompts.model_variants import detect_model_size, ModelSize
            chat_model_name = str(getattr(self.cfg, "llm_chat_model", "") or "").strip()
            if chat_model_name and detect_model_size(chat_model_name) == ModelSize.SMALL:
                print(
                    f"  ⚠️  Small model in use ({chat_model_name}). Assume it can't infer — spell out the steps for anything more involved:",
                    flush=True,
                )
                print(
                    f"      \"Tell me tomorrow's weather, then find local events for tomorrow, then recommend ones that suit the weather, {wake_title}.\"",
                    flush=True,
                )

            # Chrome MCP tip: the chrome MCP exposes a `navigate` tool that
            # takes a URL. Vague phrasing like "Open YouTube" forces the model
            # to guess a URL; "Navigate to youtube.com" maps directly to the
            # tool's argument and is more reliable on small models.
            try:
                from ..tools.registry import get_cached_mcp_tools
                mcp_tool_names = list(get_cached_mcp_tools().keys())
                has_chrome_mcp = any("chrome" in name.lower() for name in mcp_tool_names)
            except Exception:
                has_chrome_mcp = False
            if has_chrome_mcp:
                print(
                    f"  🌐 Chrome MCP detected. Name the destination URL so the browser tool can act directly:",
                    flush=True,
                )
                print(
                    f"      \"Navigate to youtube.com, {wake_title}.\"",
                    flush=True,
                )

            # Set face state to IDLE (awake and ready, waiting for wake word)
            try:
                from jarvis.activity import get_jarvis_state, JarvisState
                state_manager = get_jarvis_state()
                state_manager.set_state(JarvisState.IDLE)
            except Exception:
                pass

            self._start_audio_worker(frame_ms)
            while not self._should_stop:
                self.apply_capture_pause_reset()
                if self.capture_paused:
                    while True:
                        try:
                            self._transcription_results_q.get_nowait()
                        except queue.Empty:
                            break
                    time.sleep(0.05)
                    continue
                try:
                    result = self._transcription_results_q.get(timeout=0.2)
                except queue.Empty:
                    pass
                else:
                    self._handle_transcription_result(result)
                if not self._should_stop and not self.capture_paused:
                    self._check_query_timeout()

    def set_speech_mode(self, mode: str) -> None:
        """Switch runtime mode and release the startup wait when needed."""
        mode = str(mode or "wake_word").lower()
        mode = "push_to_talk" if mode in ("ptt", "push_to_talk", "push-to-talk") else "wake_word"
        self._speech_mode = mode
        if mode == "push_to_talk":
            self._wake_mode_event.clear()
            self.set_capture_paused("mode_ptt", True)
        else:
            self.set_capture_paused("mode_ptt", False)
            self._wake_mode_event.set()

    def _start_audio_worker(self, frame_ms: int) -> None:
        if self._should_stop or self._audio_worker_thread is not None:
            return
        self._audio_worker_thread = threading.Thread(
            target=self._run_audio_worker, args=(frame_ms,), daemon=True,
            name="jarvis-audio-frames",
        )
        self._audio_worker_thread.start()
        debug_log("started serial audio-frame worker", "voice")

    def _run_audio_worker(self, frame_ms: int) -> None:
        try:
            self._consume_audio_frames(frame_ms)
        except Exception as exc:
            debug_log(f"audio-frame worker failed ({type(exc).__name__})", "voice")
            print("  ❌ Audio-frame processing stopped. Restart Jarvis to resume listening.", flush=True)
            self.stop()

    def _finish_audio_worker(self) -> None:
        self._should_stop = True
        worker = self._audio_worker_thread
        if worker is None:
            return
        worker.join(timeout=0.5)
        self._audio_worker_thread = None
        if worker.is_alive():
            debug_log("audio-frame worker still finishing after listener shutdown", "voice")
        else:
            debug_log("finished audio-frame processing", "voice")

    def _consume_audio_frames(self, frame_ms: int) -> None:
        pre_roll_ms = int(getattr(self.cfg, "vad_pre_roll_ms", 240))
        endpoint_silence_ms = int(getattr(self.cfg, "endpoint_silence_ms", 800))
        max_utt_ms = int(getattr(self.cfg, "max_utterance_ms", 12000))
        tts_max_utt_ms = int(getattr(self.cfg, "tts_max_utterance_ms", 3000))
        pre_roll_max_frames = max(1, int(pre_roll_ms / frame_ms))
        endpoint_silence_frames = max(1, int(endpoint_silence_ms / frame_ms))
        normal_max_utt_frames = max(1, int(max_utt_ms / frame_ms))
        tts_max_utt_frames = max(1, int(tts_max_utt_ms / frame_ms))
        detector = self._shush_detector
        previous_capture = None
        # Preserve ordinary speech framing while excluding mixed blocks from acoustic stops.
        mixed_frame = False
        stream_rate = getattr(self, "_stream_samplerate", self._samplerate)
        while not self._should_stop:
            if self.capture_paused:
                self._check_audio_health()
                time.sleep(0.05)
                continue
            self._check_audio_health()

            try:
                item = self._audio_q.get(timeout=0.2)
            except queue.Empty:
                continue

            if self._should_stop or self.capture_paused:
                continue

            with self._audio_state_lock:
                if item is None:
                    # Reset marker
                    self._pending_audio = None
                    self.is_speech_active = False
                    self._silence_frames = 0
                    self._utterance_frames = []
                    self._pre_roll.clear()
                    previous_capture = None
                    continue

                if np is None:
                    continue

                if item.generation != self._audio_generation:
                    continue
                if detector is not None:
                    if previous_capture != (item.generation, item.playback, item.sequence - 1):
                        detector.reset()
                        mixed_frame = self._pending_audio is not None and len(self._pending_audio) > 0
                    previous_capture = (item.generation, item.playback, item.sequence)
                frames = self._audio_frames(item.audio)
                audio_generation = item.generation
                skip_first_shush_frame = mixed_frame
                if frames:
                    mixed_frame = False
            interrupted = None
            for index, frame in enumerate(frames):
                with self._audio_state_lock:
                    if (self._should_stop or self.capture_paused
                            or audio_generation != self._audio_generation):
                        break
                    if (
                        detector is not None
                        and item.playback is not None
                        and item.playback is self._active_playback
                        and not (index == 0 and skip_first_shush_frame)
                        and detector.feed(frame, sample_rate=stream_rate)
                    ):
                        interrupted = item.playback
                        self._clear_audio_buffers()
                        break

                    # VAD decision
                    is_voice = self._is_speech_frame(frame)
                    self._speech_frames_seen += int(is_voice)

                    if not self.is_speech_active:
                        if is_voice:
                            self.is_speech_active = True

                            # Backdate start time by pre-roll duration — the
                            # actual speech onset was before VAD triggered.
                            pre_roll_sec = len(self._pre_roll) * frame_ms / 1000.0
                            utterance_start_time = time.time() - pre_roll_sec

                            # Track utterance timing for echo detection
                            self.echo_detector.track_utterance_timing(utterance_start_time, 0.0)

                            # Seed with pre-roll
                            if self._pre_roll:
                                self._utterance_frames.extend(list(self._pre_roll))
                            self._utterance_frames.append(frame.copy())
                            self._silence_frames = 0
                        else:
                            # Maintain pre-roll buffer
                            self._pre_roll.append(frame.copy())
                            while len(self._pre_roll) > pre_roll_max_frames:
                                try:
                                    self._pre_roll.popleft()
                                except Exception:
                                    break
                    else:
                        if is_voice:
                            self._utterance_frames.append(frame.copy())
                            self._silence_frames = 0
                        else:
                            self._silence_frames += 1
                    if self.is_speech_active:
                        # Bound continuous speech as well as silent endpoints.
                        current_max_frames = tts_max_utt_frames if (self.tts and self.tts.is_speaking()) else normal_max_utt_frames
                        if self._silence_frames >= endpoint_silence_frames or len(self._utterance_frames) >= current_max_frames:
                            if len(self._utterance_frames) >= current_max_frames:
                                debug_log(f"utterance reached capture limit ({current_max_frames * frame_ms} ms)", "voice")
                            self._finalize_utterance()
                            self._pre_roll.clear()

            if interrupted is not None:
                debug_log("acoustic shush detected; interrupting captured playback request", "voice")
                print("  🤫 Shush detected, stopping speech", flush=True)
                interrupted.interrupt()

    def _finalize_utterance(self) -> None:
        """Queue a completed utterance for serial transcription."""
        if self._should_stop or self.capture_paused:
            self.is_speech_active = False
            self._silence_frames = 0
            self._utterance_frames = []
            return
        if np is None or not self._utterance_frames:
            self.is_speech_active = False
            self._silence_frames = 0
            self._utterance_frames = []
            return

        # Track when utterance ends - but don't overwrite global timing yet
        utterance_end_time = time.time()
        utterance_start_time = self.echo_detector._utterance_start_time

        if self.cfg.voice_debug:
            utterance_duration = utterance_end_time - utterance_start_time if utterance_start_time > 0 else 0
            start_time_str = datetime.fromtimestamp(utterance_start_time).strftime('%H:%M:%S.%f')[:-3] if utterance_start_time > 0 else "N/A"
            end_time_str = datetime.fromtimestamp(utterance_end_time).strftime('%H:%M:%S.%f')[:-3]
            debug_log(f"utterance captured: duration={utterance_duration:.2f}s (started: {start_time_str}, ended: {end_time_str})", "voice")

        # The intent judge classifies engagement using the full utterance.
        try:
            audio = np.concatenate(self._utterance_frames, axis=0).flatten()
        except Exception:
            audio = None

        # Calculate energy before clearing frames for transcript processing
        utterance_energy = self._calculate_audio_energy(self._utterance_frames[-10:] if self._utterance_frames else [])
        peak_frame_energy = max(
            (self._calculate_audio_energy([frame]) for frame in self._utterance_frames),
            default=0.0,
        )

        # Reset state before processing
        self.is_speech_active = False
        self._silence_frames = 0
        self._utterance_frames = []

        if audio is None or audio.size == 0:
            return

        if not (peak_frame_energy >= self.cfg.voice_min_energy):
            debug_log("utterance stays below the configured voice energy floor, ignoring", "voice")
            self.state_manager.check_hot_window_expiry(self.cfg.voice_debug)
            return

        # Resample to Whisper's expected rate if the stream ran at a different rate
        stream_rate = getattr(self, "_stream_samplerate", self._samplerate)
        if stream_rate != self._samplerate:
            audio = _resample(audio, stream_rate, self._samplerate)

        # Filter short audio
        audio_duration = len(audio) / self._samplerate
        min_duration = getattr(self.cfg, "whisper_min_audio_duration", 0.3)
        if audio_duration < min_duration:
            debug_log(f"audio too short ({audio_duration:.2f}s < {min_duration}s), ignoring", "voice")
            self.state_manager.check_hot_window_expiry(self.cfg.voice_debug)
            return

        job = _TranscriptionJob(
            audio=audio,
            start_time=utterance_start_time,
            end_time=utterance_end_time,
            energy=utterance_energy,
            capture_generation=self._capture_generation,
            captured_during_tts=(
                self.echo_detector._tts_start_time > 0
                and utterance_end_time >= self.echo_detector._tts_start_time
                and (
                    (self.tts is not None and self.tts.is_speaking())
                    or utterance_start_time < (
                        self.echo_detector._last_tts_finish_time
                        + self.echo_detector.echo_tolerance
                    )
                )
            ),
            captured_tts_start_time=self.echo_detector._tts_start_time,
        )
        try:
            self._transcription_jobs_q.put_nowait(job)
        except queue.Full:
            debug_log("transcription backlog full; utterance discarded", "voice")
            print("  ⚠️  STT is behind; this utterance was not transcribed.", flush=True)
            self.state_manager.check_hot_window_expiry(self.cfg.voice_debug)

    def _decode_faster_whisper(self, audio):
        """Decode under the shared lock, recovering once from a CUDA runtime error."""
        with self.transcribe_lock:
            try:
                return self._decode_faster_whisper_locked(audio)
            except Exception as error:
                message = str(error).lower()
                cuda_failure = any(token in message for token in ("cuda", "cublas", "cudnn"))
                if (self._whisper_device != "cuda" or not cuda_failure
                        or self._whisper_cpu_recovery_attempted):
                    raise
                self._whisper_cpu_recovery_attempted = True
                debug_log(f"CUDA transcription failed; attempting CPU recovery: {error}", "voice")
                print("  ⚠️ CUDA speech recognition failed, switching to CPU (this may be slower)", flush=True)
                # Never replace the single Whisper instance at runtime. A CUDA
                # failure must surface instead of silently loading a second model.
                raise RuntimeError(
                    "CUDA Whisper transcription failed; the single Whisper instance was not reloaded"
                )

    def _decode_faster_whisper_locked(self, audio):
        """Consume lazy segments before releasing the shared model lock."""
        cpu_mode = self._whisper_device == "cpu"
        segments, info = self.model.transcribe(
            audio, **_whisper_transcribe_kwargs(self.cfg, cpu_mode),
        )
        decoded = list(segments)
        if not decoded:
            debug_log("Whisper speech guard returned no segments", "voice")
        return decoded, info

    def _ensure_whisper_loaded(self) -> bool:
        """Lazy-load Whisper for fallback use. Returns True on success.

        Vosk (including auto) never uses Whisper; only the explicit Whisper
        engine uses Whisper. The legacy fallback flag is ignored.
        """
        if self._stt_engine != "whisper":
            # Vosk (including auto) is exclusive; the legacy fallback flag
            # is ignored. Select whisper explicitly to use Whisper.
            debug_log("Whisper fallback disabled; Vosk is exclusive", "voice")
            return False
        if self._whisper_backend in ("faster-whisper", "mlx"):
            return self.model is not None or self._whisper_backend == "mlx"
        if not FASTER_WHISPER_AVAILABLE:
            return False
        try:
            if self._stt_manager is not None:
                self._stt_manager.get_whisper(self.cfg)
                engine = self._stt_manager
                self.model = engine._whisper_model
                self._whisper_backend = engine._whisper_backend
                self._whisper_device = engine._whisper_device
                self._mlx_model_repo = engine._mlx_repo
                debug_log("Whisper fallback using central STT manager", "voice")
                print("  🎤 Whisper fallback using central STT manager", flush=True)
                return True
            model_name = getattr(self.cfg, "whisper_model", "tiny")
            cpu_threads = _whisper_cpu_threads(self.cfg)
            self.model = _load_faster_whisper_model(
                model_name, device="cpu", compute_type="int8", cpu_threads=cpu_threads,
            )
            self._whisper_backend = "faster-whisper"
            self._whisper_device = "cpu"
            debug_log("Whisper fallback model loaded on demand", "voice")
            print("  🎤 Whisper fallback model loaded on demand", flush=True)
            return True
        except Exception as exc:
            debug_log(f"Whisper fallback load failed: {type(exc).__name__}", "voice")
            return False

    def _transcribe_audio(self, audio) -> tuple[str, Optional[str], tuple[LowConfidenceEvent, ...]]:
        """Run the configured STT engine and return text, language and events."""
        # Vosk (including auto) is exclusive. Whisper only runs when the
        # engine was explicitly selected as "whisper".
        use_whisper = self._stt_engine == "whisper"

        if self._stt_engine in ("vosk", "auto"):
            if self._vosk is None:
                print("  ⚠️ Vosk is not configured; Whisper is not used "
                      "(select whisper explicitly)", flush=True)
                return "", None, ()
            import time as _time
            vosk_failed = False
            # Skip Vosk if circuit breaker is active
            if _time.monotonic() < getattr(self._vosk, "_disabled_until", 0.0):
                debug_log("Vosk circuit breaker active", "voice")
                print("  ⚠️ Vosk disabled (circuit breaker)", flush=True)
                vosk_failed = True
            else:
                try:
                    text = self._vosk.transcribe(audio, sample_rate=self._samplerate)
                    if text is None:
                        debug_log("Vosk transcription failed (no response)", "voice")
                        print("  ⚠️ Vosk transcription failed: no response", flush=True)
                        vosk_failed = True
                    else:
                        text = text.strip()
                        if text:
                            print(f"  🎤 STT: Home Assistant Vosk -> {text!r}", flush=True)
                            debug_log("STT: Home Assistant Vosk", "voice")
                            return text, str(getattr(self.cfg, "vosk_language", "de")), ()
                        # Empty transcript is a legitimate "no speech" result
                        debug_log("Vosk returned empty transcript (no speech)", "voice")
                        return "", str(getattr(self.cfg, "vosk_language", "de")), ()
                except Exception as exc:
                    debug_log(f"Vosk transcription error: {type(exc).__name__}", "voice")
                    print(f"  ⚠️ Vosk transcription failed: {type(exc).__name__}", flush=True)
                    vosk_failed = True

            if vosk_failed:
                print("  ⚠️ Vosk unavailable; Whisper is not used "
                      "(select whisper explicitly)", flush=True)
                return "", None, ()

        if not use_whisper:
            return "", None, ()

        detected = None
        low_confidence_events = []
        try:
            if self._whisper_backend == "mlx":
                # MLX Whisper transcription
                with self.transcribe_lock:
                    result = mlx_whisper.transcribe(
                        audio,
                        path_or_hf_repo=self._mlx_model_repo,
                        language="de",
                    )

                # Capture Whisper's auto-detected language (ISO-639-1) so
                # downstream tools can pick locale-appropriate resources.
                detected = result.get("language")

                # Filter segments by confidence (MLX Whisper returns segments with avg_logprob)
                min_confidence = getattr(self.cfg, "whisper_min_confidence", 0.3)
                marginal_threshold = min_confidence / 3  # Show user-visible log for marginal confidence
                no_speech_threshold = getattr(self.cfg, "whisper_no_speech_threshold", 0.5)
                segments = result.get("segments", [])

                if segments:
                    filtered_texts = []
                    for seg in segments:
                        avg_logprob = seg.get("avg_logprob", 0)
                        no_speech_prob = seg.get("no_speech_prob", 0)

                        # Convert avg_logprob to confidence (typically -1 to 0, so add 1)
                        confidence = min(1.0, max(0.0, avg_logprob + 1.0))
                        seg_text = seg.get("text", "").strip()

                        # Hard filter: high no_speech_prob means no real speech regardless of logprob.
                        if is_whisper_hallucination(no_speech_prob, no_speech_threshold):
                            debug_log(f"MLX segment filtered (no_speech_prob={no_speech_prob:.2f}): '{seg_text[:50]}'", "voice")
                            continue

                        if confidence < min_confidence:
                            if self.on_low_confidence is not None:
                                low_confidence_events.append(
                                    LowConfidenceEvent(confidence, seg.get("text", ""))
                                )
                            if confidence >= marginal_threshold:
                                # Marginal confidence - show in log viewer (not debug)
                                print(f"🔇 Low confidence ({confidence:.2f}): \"{seg_text[:50]}...\"", flush=True)
                            else:
                                # Very low confidence - debug only
                                debug_log(f"MLX segment filtered (confidence={confidence:.2f}): '{seg_text[:50]}'", "voice")
                            continue

                        filtered_texts.append(seg.get("text", ""))

                    text = " ".join(filtered_texts).strip()
                else:
                    # Fallback to full text if no segments
                    text = result.get("text", "").strip()
            else:
                segments_list, _info = self._decode_faster_whisper(audio)
                # Capture the detected language (faster-whisper exposes it
                # on the info object). Guard against older API variants
                # where the attribute may be absent.
                detected = getattr(_info, "language", None)
                filtered_segments, low_confidence_events = self._filter_noisy_segments(segments_list)
                text = " ".join(seg.text for seg in filtered_segments).strip()
        except _WhisperModelMemoryError:
            return "", None, ()
        except Exception as e:
            debug_log(f"transcription error: {e}", "voice")
            if sys.platform == 'win32':
                print(f"  ❌ Whisper error: {e}", flush=True)
            return "", None, ()
        return text, detected if isinstance(detected, str) and detected else None, tuple(low_confidence_events)
