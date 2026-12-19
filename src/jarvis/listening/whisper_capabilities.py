"""Whisper engine capabilities shared by runtime and desktop configuration."""

from threading import Lock
from types import ModuleType

from ..debug import debug_log


TURBO_MIN_FASTER_WHISPER_VERSION = "1.1.0"
_mlx_import_lock = Lock()
_mlx_backend: ModuleType | None = None
_mlx_import_failed = False


def load_mlx_whisper() -> ModuleType | None:
    """Share the optional native backend and avoid repeating failed initialisation."""
    global _mlx_backend, _mlx_import_failed
    with _mlx_import_lock:
        if _mlx_backend is not None or _mlx_import_failed:
            return _mlx_backend

        try:
            import mlx_whisper
        except Exception as error:
            if isinstance(error, ModuleNotFoundError) and error.name == "mlx_whisper":
                # Setup can install a missing package in the current process.
                return None
            # Native initialisation can leave registrations behind on failure.
            _mlx_import_failed = True
            diagnostic = f"MLX Whisper unavailable for this process ({type(error).__name__})"
        else:
            _mlx_backend = mlx_whisper
            diagnostic = "MLX Whisper loaded"
        backend = _mlx_backend
    debug_log(diagnostic, "voice")
    return backend


def mlx_whisper_initialisation_failed() -> bool:
    """Whether the process needs to restart before it can retry MLX."""
    with _mlx_import_lock:
        return _mlx_import_failed


def is_faster_whisper_turbo_supported() -> bool:
    """Whether the importable faster-whisper engine supports large-v3-turbo."""
    try:
        import faster_whisper
        from packaging.version import Version

        return Version(faster_whisper.__version__) >= Version(TURBO_MIN_FASTER_WHISPER_VERSION)
    except Exception:
        return False
