"""
Dictation Engine — hold a hotkey to record speech, release to paste transcription.

Completely independent from the assistant pipeline (no wake words, intent judge,
profiles, or TTS). Uses a shared Whisper model reference to avoid double memory.
"""

from __future__ import annotations

import contextlib
from concurrent.futures import Future
from functools import partial
import io
import math
import os
import platform
import struct
import sys
import threading
import time
import wave
from typing import Any, Callable, Optional

from ..debug import debug_log
from ..utils.audio_lock import portaudio_lock
from ..utils.audio_capture import mono_capture, open_input_stream, resolve_input_device
from .history import DictationHistory, HistoryUpdateError

# Optional imports — graceful degradation when dependencies are missing.
# sounddevice raises OSError (not ImportError) when the PortAudio shared
# library itself is missing, so both must be treated as "no audio".
try:
    import sounddevice as sd
    import numpy as np
except (ImportError, OSError) as _audio_import_error:
    sd = None
    np = None
    debug_log(f"audio backend unavailable, dictation disabled: {_audio_import_error!r}", "dictation")

# pynput can fail with non-ImportError exceptions too (e.g. no X display
# on headless Linux), and a broken hotkey backend must not crash the app.
_pynput_package_missing = False
try:
    from pynput import keyboard as pynput_keyboard
except Exception as _pynput_import_error:
    pynput_keyboard = None
    _pynput_package_missing = (
        isinstance(_pynput_import_error, ModuleNotFoundError)
        and _pynput_import_error.name == "pynput"
    )
    debug_log(f"pynput unavailable, dictation hotkey disabled: {_pynput_import_error!r}", "dictation")


def _create_keyboard_listener(*, on_press, on_release):
    """Create a hotkey listener with Quartz-native character decoding on macOS."""
    listener_class = pynput_keyboard.Listener
    if sys.platform == "darwin":
        from pynput._util.darwin import ListenerMixin

        class QuartzKeyboardListener(listener_class):
            def _run(self):
                # Key characters come from CGEventKeyboardGetUnicodeString.
                # The keyboard-layout context is unused by the event decoder
                # and its Carbon TSM query requires the main dispatch queue.
                ListenerMixin._run(self)

        listener_class = QuartzKeyboardListener
        debug_log("using Quartz hotkey listener without Carbon keyboard-layout queries", "dictation")
    return listener_class(on_press=on_press, on_release=on_release)


# ---------------------------------------------------------------------------
# Beep generation
# ---------------------------------------------------------------------------

def _generate_beep_wav(freq: float = 520, duration: float = 0.10) -> bytes:
    """Generate a short beep as in-memory WAV bytes."""
    sample_rate = 44100
    num_samples = int(sample_rate * duration)
    samples: list[int] = []

    for i in range(num_samples):
        t = i / sample_rate
        attack = 1 - math.exp(-t * 800)
        decay = math.exp(-t * 30)
        envelope = attack * decay
        sample = envelope * math.sin(2 * math.pi * freq * t)
        sample_int = int(sample * 32767 * 0.6)
        samples.append(max(-32768, min(32767, sample_int)))

    buf = io.BytesIO()
    with wave.open(buf, 'wb') as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(struct.pack(f'<{len(samples)}h', *samples))

    return buf.getvalue()


_START_BEEP: Optional[bytes] = None
_STOP_BEEP: Optional[bytes] = None


def _get_start_beep() -> bytes:
    global _START_BEEP
    if _START_BEEP is None:
        _START_BEEP = _generate_beep_wav(freq=700, duration=0.08)
    return _START_BEEP


def _get_stop_beep() -> bytes:
    global _STOP_BEEP
    if _STOP_BEEP is None:
        _STOP_BEEP = _generate_beep_wav(freq=440, duration=0.10)
    return _STOP_BEEP


def _play_beep(wav_data: bytes) -> None:
    """Play a beep non-blockingly on the current platform."""
    system = platform.system().lower()
    try:
        if system == "windows":
            import winsound
            winsound.PlaySound(wav_data, winsound.SND_MEMORY | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        elif sd is not None and np is not None:
            # Cross-platform fallback via sounddevice
            _play_beep_sd(wav_data)
    except Exception as exc:
        debug_log(f"beep playback failed: {exc}", "dictation")


def _play_beep_sd(wav_data: bytes) -> None:
    """Play WAV bytes via sounddevice (blocking but short)."""
    # Parse minimal WAV to extract PCM data
    # Skip to 'data' chunk
    idx = wav_data.find(b"data")
    if idx < 0:
        return
    data_start = idx + 8  # skip 'data' + size u32
    pcm = wav_data[data_start:]
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    # sd.play opens and closes a stream internally — lifecycle work that
    # must be serialised with every other PortAudio user (see audio_lock).
    with portaudio_lock:
        with _suppress_stderr():
            sd.play(samples, samplerate=44100, blocking=True)


# ---------------------------------------------------------------------------
# Clipboard / paste helpers
# ---------------------------------------------------------------------------

def _clipboard_paste(text: str) -> None:
    """Copy *text* to clipboard and simulate Ctrl+V (Cmd+V on macOS)."""
    if not text:
        return

    system = platform.system().lower()

    # --- put text on clipboard ---
    try:
        if system == "windows":
            _clipboard_windows(text)
        elif system == "darwin":
            _clipboard_macos(text)
        else:
            _clipboard_linux(text)
        debug_log(f"clipboard set ({len(text)} chars)", "dictation")
    except Exception as exc:
        debug_log(f"clipboard write failed: {type(exc).__name__}", "dictation")
        print("  ⚠️ Dictation could not be copied to the clipboard.", flush=True)
        return

    # --- simulate paste keystroke ---
    # Delay to ensure all hotkey modifiers are fully released before pasting.
    time.sleep(0.2)

    # On macOS, use CGEvent API directly — avoids pynput modifier state
    # conflicts and doesn't need separate osascript permissions.
    if system == "darwin":
        if _check_macos_accessibility() and _paste_cgevent():
            debug_log("paste sent via CGEvent", "dictation")
            return
        debug_log("native paste unavailable; dictated text retained on clipboard", "dictation")
        print("  ⚠️  Dictation could not be pasted automatically. The text is on your "
              "clipboard; paste it manually with Cmd+V.", flush=True)
        return

    if pynput_keyboard is not None:
        try:
            ctrl = pynput_keyboard.Controller()
            mod = pynput_keyboard.Key.ctrl

            # Release held hotkey modifiers before sending the paste shortcut.
            try:
                for release_key in (
                    pynput_keyboard.Key.ctrl_l,
                    pynput_keyboard.Key.ctrl_r,
                    pynput_keyboard.Key.alt_l,
                    pynput_keyboard.Key.alt_r,
                    pynput_keyboard.Key.shift_l,
                    pynput_keyboard.Key.shift_r,
                    pynput_keyboard.Key.cmd,
                    pynput_keyboard.Key.cmd_r,
                ):
                    try:
                        ctrl.release(release_key)
                    except Exception:
                        pass
            except Exception:
                pass

            time.sleep(0.05)
            try:
                ctrl.press(mod)
                ctrl.tap("v")
            finally:
                ctrl.release(mod)
            debug_log("paste keystroke sent via pynput", "dictation")
            return
        except Exception as exc:
            debug_log(f"automatic paste failed: {type(exc).__name__}", "dictation")
    else:
        debug_log("pynput unavailable, cannot simulate paste", "dictation")

    print("  ⚠️ Dictation could not complete automatic paste. The text is on your "
          "clipboard; use Ctrl+V if needed.", flush=True)


def _clipboard_windows(text: str) -> None:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    # Set proper return/argument types so handles aren't truncated on 64-bit.
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.CloseClipboard.restype = wintypes.BOOL
    user32.EmptyClipboard.restype = wintypes.BOOL
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.SetClipboardData.restype = wintypes.HANDLE
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = wintypes.HANDLE
    kernel32.GlobalLock.argtypes = [wintypes.HANDLE]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [wintypes.HANDLE]
    kernel32.GlobalUnlock.restype = wintypes.BOOL
    kernel32.GlobalFree.argtypes = [wintypes.HANDLE]
    kernel32.GlobalFree.restype = wintypes.HANDLE

    CF_UNICODETEXT = 13
    GMEM_MOVEABLE = 0x0002

    if not user32.OpenClipboard(None):
        raise OSError("OpenClipboard failed")
    try:
        user32.EmptyClipboard()
        encoded = text.encode("utf-16-le") + b"\x00\x00"
        h = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(encoded))
        if not h:
            raise OSError("GlobalAlloc failed")
        ptr = kernel32.GlobalLock(h)
        if not ptr:
            kernel32.GlobalFree(h)
            raise OSError("GlobalLock failed")
        ctypes.memmove(ptr, encoded, len(encoded))
        kernel32.GlobalUnlock(h)
        if not user32.SetClipboardData(CF_UNICODETEXT, h):
            kernel32.GlobalFree(h)
            raise OSError("SetClipboardData failed")
    finally:
        user32.CloseClipboard()


def _clipboard_macos(text: str) -> None:
    import subprocess
    subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)


def _check_macos_accessibility() -> bool:
    """Check if the process has macOS Accessibility permission.

    Returns True if granted, False if not. On first denial, opens
    System Settings to the Accessibility pane so the user can grant it.
    """
    global _accessibility_warned
    try:
        import ctypes
        ats = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        # AXIsProcessTrusted() -> Boolean
        ats.AXIsProcessTrusted.restype = ctypes.c_bool
        trusted = ats.AXIsProcessTrusted()
        if not trusted and not _accessibility_warned:
            _accessibility_warned = True
            debug_log("Accessibility permission not granted, opening System Settings", "dictation")
            import subprocess
            subprocess.Popen([
                "open",
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
            ])
        return trusted
    except Exception as exc:
        debug_log(f"Accessibility check failed: {exc}", "dictation")
        return False


# Track whether we've already warned about Accessibility
_accessibility_warned = False


def _paste_cgevent() -> bool:
    """Use macOS CGEvent API to send Cmd+V — avoids pynput modifier conflicts."""
    try:
        import ctypes

        # Load frameworks by absolute path (find_library can miss them)
        cg = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
        )
        cf = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        )

        # CGEventCreateKeyboardEvent(source, virtualKey, keyDown) -> CGEventRef
        cg.CGEventCreateKeyboardEvent.restype = ctypes.c_void_p
        cg.CGEventCreateKeyboardEvent.argtypes = [
            ctypes.c_void_p, ctypes.c_uint16, ctypes.c_bool,
        ]
        # CGEventSetFlags(event, flags)
        cg.CGEventSetFlags.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        cg.CGEventSetFlags.restype = None
        # CGEventPost(tap, event)
        cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        cg.CGEventPost.restype = None
        # CFRelease(cf) — lives in CoreFoundation
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        cf.CFRelease.restype = None

        kCGHIDEventTap = 0
        kVK_V = 9  # macOS virtual keycode for 'v'
        kCGEventFlagMaskCommand = 0x100000

        # Prepare the complete key pair before sending any input.
        event_down = cg.CGEventCreateKeyboardEvent(None, kVK_V, True)
        if not event_down:
            debug_log("CGEvent: failed to create key-down event", "dictation")
            return False
        event_up = None
        try:
            event_up = cg.CGEventCreateKeyboardEvent(None, kVK_V, False)
            if not event_up:
                debug_log("CGEvent: failed to create key-up event", "dictation")
                return False
            cg.CGEventSetFlags(event_down, kCGEventFlagMaskCommand)
            cg.CGEventSetFlags(event_up, kCGEventFlagMaskCommand)
            cg.CGEventPost(kCGHIDEventTap, event_down)
            time.sleep(0.01)
            cg.CGEventPost(kCGHIDEventTap, event_up)
            return True
        finally:
            if event_up:
                cf.CFRelease(event_up)
            cf.CFRelease(event_down)
    except Exception as exc:
        debug_log(f"CGEvent paste failed: {exc}", "dictation")
        return False


def _clipboard_linux(text: str) -> None:
    import shutil
    import subprocess
    for cmd in ("xclip", "xsel", "wl-copy"):
        path = shutil.which(cmd)
        if path:
            args = [path]
            if cmd == "xclip":
                args += ["-selection", "clipboard"]
            elif cmd == "xsel":
                args += ["--clipboard", "--input"]
            subprocess.run(args, input=text.encode("utf-8"), check=True)
            return
    debug_log("no clipboard tool found (xclip/xsel/wl-copy)", "dictation")


# ---------------------------------------------------------------------------
# C-level stderr suppression (for PortAudio warnings)
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _suppress_stderr():
    """Temporarily redirect C-level stderr to /dev/null.

    PortAudio logs warnings like ``||PaMacCore (AUHAL)|| Error on line …``
    directly to file descriptor 2. Python's contextlib.redirect_stderr only
    catches Python-level writes, so we dup the real fd instead.
    """
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        old_stderr = os.dup(2)
        os.dup2(devnull, 2)
        os.close(devnull)
    except Exception:
        yield
        return
    try:
        yield
    finally:
        os.dup2(old_stderr, 2)
        os.close(old_stderr)


# ---------------------------------------------------------------------------
# Audio resampling
# ---------------------------------------------------------------------------

def _resample(audio, from_rate: int, to_rate: int):
    """Resample a 1-D float32 numpy array from *from_rate* to *to_rate*."""
    if from_rate == to_rate or np is None:
        return audio
    duration = len(audio) / from_rate
    target_len = int(duration * to_rate)
    # Linear interpolation — good enough for speech fed to Whisper
    indices = np.linspace(0, len(audio) - 1, target_len)
    return np.interp(indices, np.arange(len(audio)), audio).astype(np.float32)


# ---------------------------------------------------------------------------
# Custom dictionary & LLM post-processing
# ---------------------------------------------------------------------------

def _apply_custom_dictionary(text: str, dictionary: list) -> str:
    """Apply custom dictionary corrections to transcribed text.

    Each entry in *dictionary* is a string. The dictionary is used to fix
    common mis-transcriptions (e.g. "Jarvice" → "Jarvis") by doing
    case-insensitive replacement.  Entries can be ``"wrong -> right"`` pairs
    or single terms that Whisper should have produced verbatim.
    """
    for entry in dictionary:
        if not isinstance(entry, str):
            continue
        if " -> " in entry:
            wrong, _, right = entry.partition(" -> ")
            wrong, right = wrong.strip(), right.strip()
            if wrong and right:
                # Case-insensitive whole-word replacement
                import re
                text = re.sub(
                    r"(?i)\b" + re.escape(wrong) + r"\b",
                    right,
                    text,
                )
    return text


def _llm_clean_dictation(text: str, cfg, *, model: str = "gemma4:e2b", thinking: bool = False) -> str:
    """Use the configured chat backend to remove filler words and tidy
    dictation output. Falls back to the original text if the LLM is
    unreachable, slow, or returns nothing usable."""
    if cfg is None:
        return text

    from ..llm import get_llm_backend

    system_prompt = (
        "Clean dictated text by removing filler words, hesitations, and false "
        "starts. Keep the meaning and language identical. Return ONLY the "
        "cleaned text, nothing else."
    )
    # Filler removal is a rewrite task, not a classification: the output
    # scales with the dictated text, so a fixed token cap would silently
    # truncate long dictations (the tail would be pasted half-cleaned or
    # lost). Cap proportionally instead — ~2x the input's token estimate
    # (≈ len/4) with a floor, so short utterances stay bounded while long
    # ones are never cut. The 5s timeout is the real anti-runaway backstop.
    cap = max(64, len(text) // 2)
    try:
        cleaned = get_llm_backend(cfg).direct(
            model, system_prompt, text,
            timeout_sec=5.0,
            thinking=thinking,
            max_tokens=cap,
        )
        if cleaned and cleaned.strip():
            cleaned = cleaned.strip()
            debug_log(f"LLM filler removal: {text!r} → {cleaned!r}", "dictation")
            return cleaned
    except Exception as exc:
        debug_log(f"LLM filler removal failed (using raw text): {exc}", "dictation")
    return text


# ---------------------------------------------------------------------------
# Hotkey string parsing
# ---------------------------------------------------------------------------

_MODIFIER_MAP = {
    "ctrl": "ctrl_l",
    "shift": "shift_l",
    "alt": "alt_l",
    "cmd": "cmd",
    "super": "cmd",
    "win": "cmd",
}


def format_hotkey_display(combo: str) -> str:
    """Format a hotkey string for human-readable display.

    On Windows, ``cmd`` is shown as ``Win``.  On macOS, ``cmd`` stays as
    ``Cmd`` and ``alt`` becomes ``Option``.  Key parts are title-cased and
    joined with `` + ``.
    """
    system = platform.system().lower()
    parts = [p.strip().lower() for p in combo.split("+") if p.strip()]

    display_parts: list[str] = []
    for part in parts:
        if part in ("cmd", "super", "win"):
            if system == "windows":
                display_parts.append("Win")
            else:
                display_parts.append("Cmd")
        elif part == "alt" and system == "darwin":
            display_parts.append("Option")
        else:
            display_parts.append(part.capitalize())

    return " + ".join(display_parts)


def parse_hotkey(combo: str):
    """Parse a hotkey string like ``'ctrl+shift+d'`` into pynput key objects.

    Returns a tuple of ``(frozenset_of_modifiers, trigger_key_or_None)``.
    Modifier-only combos (e.g. ``'ctrl+cmd'``) are valid — *trigger* is
    ``None`` and the hotkey activates when all modifiers are held.
    """
    if pynput_keyboard is None:
        if _pynput_package_missing:
            raise RuntimeError("pynput is not installed")
        message = "pynput could not initialise the keyboard backend"
        if sys.platform.startswith("linux"):
            message += ". Check X11 support in your desktop session"
        raise RuntimeError(message)

    parts = [p.strip().lower() for p in combo.split("+") if p.strip()]
    if not parts:
        raise ValueError("empty hotkey string")

    modifiers: set = set()
    trigger = None

    for part in parts:
        mapped = _MODIFIER_MAP.get(part)
        if mapped:
            key_obj = getattr(pynput_keyboard.Key, mapped, None)
            if key_obj is not None:
                modifiers.add(key_obj)
        else:
            # It's a regular key
            if len(part) == 1:
                trigger = pynput_keyboard.KeyCode.from_char(part)
            else:
                key_obj = getattr(pynput_keyboard.Key, part, None)
                if key_obj is not None:
                    trigger = key_obj
                else:
                    raise ValueError(f"unknown key: {part}")

    if not modifiers and trigger is None:
        raise ValueError("hotkey must contain at least one key")

    return frozenset(modifiers), trigger


# ---------------------------------------------------------------------------
# Stream cleanup
# ---------------------------------------------------------------------------

def _close_stream(stream: Any) -> None:
    """Stop and close a sounddevice InputStream, swallowing errors."""
    if stream is None:
        return
    with portaudio_lock:
        try:
            stream.stop()
        except Exception as exc:
            debug_log(f"stream.stop() failed: {exc}", "dictation")
        try:
            stream.close()
        except Exception as exc:
            debug_log(f"stream.close() failed: {exc}", "dictation")


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------


class DictationEngine:
    """Hold-to-dictate engine.

    Parameters
    ----------
    whisper_model_ref : callable
        ``lambda`` returning the shared Whisper model (or *None* if not ready).
    whisper_backend_ref : callable
        ``lambda`` returning ``"mlx"`` or ``"faster-whisper"``.
    mlx_repo_ref : callable
        ``lambda`` returning the MLX HuggingFace repo string (or *None*).
    hotkey : str
        Hotkey combination, e.g. ``"ctrl+shift+d"``.
    sample_rate : int
        Audio sample rate (should match Whisper expectations, default 16000).
    on_dictation_start : callable | None
        Called when recording starts (for face state, listener pause, etc.).
    on_dictation_processing_start : callable | None
        Called after the user releases the hotkey, once audio has been captured
        and the stop beep has played, just before transcription begins. Used by
        the UI to switch the face into a "processing" state while we transcribe
        and paste.
    on_dictation_end : callable | None
        Called when the full dictation cycle (recording + transcription +
        paste) has finished.
    transcribe_lock : threading.Lock | None
        Lock shared with the voice listener to serialise Whisper calls.
    on_dictation_result : callable | None
        Called with ``(entry_dict)`` after a successful dictation is saved
        to history. Used by the UI to update the history window.
    """

    def __init__(
        self,
        whisper_model_ref: Callable[[], Any],
        whisper_backend_ref: Callable[[], Optional[str]],
        mlx_repo_ref: Callable[[], Optional[str]],
        hotkey: str = "ctrl+shift+d",
        sample_rate: int = 16000,
        on_dictation_start: Optional[Callable[[], None]] = None,
        on_dictation_processing_start: Optional[Callable[[], None]] = None,
        on_dictation_end: Optional[Callable[[], None]] = None,
        transcribe_lock: Optional[threading.Lock] = None,
        on_dictation_result: Optional[Callable] = None,
        history: Optional[DictationHistory] = None,
        voice_device: Optional[str] = None,
        filler_removal: bool = False,
        custom_dictionary: Optional[list] = None,
        cfg: Any = None,
        chat_model: str = "gemma4:e2b",
        thinking: bool = False,
    ) -> None:
        self._whisper_model_ref = whisper_model_ref
        self._whisper_backend_ref = whisper_backend_ref
        self._mlx_repo_ref = mlx_repo_ref
        self._target_sample_rate = sample_rate  # Whisper expects this rate
        self._stream_sample_rate = sample_rate  # Actual device rate (may differ)
        self._on_dictation_start = on_dictation_start
        self._on_dictation_processing_start = on_dictation_processing_start
        self._on_dictation_end = on_dictation_end
        self._on_dictation_result = on_dictation_result
        self._transcribe_lock = transcribe_lock or threading.Lock()
        self.history = history or DictationHistory()
        self._voice_device = voice_device
        self._filler_removal = filler_removal
        self._custom_dictionary = custom_dictionary or []
        self._cfg = cfg
        self._chat_model = chat_model
        self._thinking = thinking

        # Parse hotkey
        self._modifiers, self._trigger = parse_hotkey(hotkey)
        self._hotkey_str = hotkey

        # State
        self._recording = False
        self._hands_free = False  # True when in continuous (double-tap) mode
        self._audio_frames: list = []
        self._stream: Optional[Any] = None
        self._stream_start_result: Optional[Future[bool]] = None
        self._listener: Optional[Any] = None
        self._listener_generation = 0
        self._pressed_modifiers: set = set()
        self._record_start_time: float = 0.0
        self._lock = threading.RLock()
        self._started = False
        self._stopped = False
        self._lifecycle_active = False
        # Monotonic recording-session token. Each press increments it; the
        # _begin_recording worker only mutates engine state while its token
        # is still current, so a stale worker from a superseded press can
        # never clobber a newer session or leak a live stream.
        self._session = 0

        # Double-tap detection for hands-free mode
        self._pending_tap: Optional[tuple[int, float]] = None  # session, release time
        self._double_tap_window: float = 0.4  # seconds

        # Suppress recording activation during clipboard paste (the pynput
        # Controller used for paste sends synthetic key events that the
        # listener would otherwise interpret as a fresh hotkey press).
        self._paste_in_progress = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start listening for the hotkey."""
        if pynput_keyboard is None:
            debug_log("pynput keyboard unavailable, dictation disabled", "dictation")
            return
        if sd is None:
            debug_log("sounddevice not available — dictation disabled", "dictation")
            return
        if self._started:
            return

        # macOS 26+ hotkey support is disabled by the platform safety policy.
        # Synthetic Quartz decoding checks do not establish that live event
        # taps work safely on this release with Accessibility permission.
        if sys.platform == "darwin":
            try:
                mac_ver = platform.mac_ver()[0]
                major = int(mac_ver.split(".")[0]) if mac_ver else 0
            except (ValueError, IndexError):
                major = 0
            if major >= 26:
                debug_log(
                    f"pynput disabled on macOS {mac_ver} "
                    "(TSM main-thread assertion)", "dictation",
                )
                print(
                    "  ⚠️  Dictation is not available on macOS 26+ "
                    "(pynput keyboard listener incompatibility)",
                    flush=True,
                )
                return

        with self._lock:
            self._listener_generation += 1
            generation = self._listener_generation
            self._pressed_modifiers.clear()
            self._pending_tap = None
            self._stopped = False

        self._listener = _create_keyboard_listener(
            on_press=partial(self._handle_listener_key, generation, True),
            on_release=partial(self._handle_listener_key, generation, False),
        )
        self._listener.start()
        self._started = True
        debug_log(f"dictation engine started (hotkey: {self._hotkey_str})", "dictation")

    def stop(self) -> None:
        """Stop the dictation engine and clean up."""
        with self._lock:
            if not self._stopped:
                self._stopped = True
                self._session += 1
                self._listener_generation += 1
            self._pressed_modifiers.clear()
            self._pending_tap = None
            token = self._session
        self._stop_recording(discard=True)
        with self._lock:
            if self._lifecycle_active:
                self._notify_session(token, 'idle')
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self._started = False
        debug_log("dictation engine stopped", "dictation")

    @property
    def is_recording(self) -> bool:
        return self._recording

    def set_on_dictation_result(self, callback: Optional[Callable]) -> None:
        """Set the callback invoked after a successful dictation."""
        self._on_dictation_result = callback

    # ------------------------------------------------------------------
    # Key event handlers
    # ------------------------------------------------------------------

    def _handle_listener_key(self, generation: int, pressed: bool, key) -> None:
        with self._lock:
            if self._stopped or generation != self._listener_generation:
                return
            if pressed:
                self._on_key_press(key)
            else:
                self._on_key_release(key)

    def _normalise_key(self, key) -> Any:
        """Normalise a key event to compare against our parsed trigger/modifiers."""
        # pynput sometimes gives KeyCode with vk but char=None for modified combos
        if hasattr(key, "char") and key.char is not None:
            return pynput_keyboard.KeyCode.from_char(key.char.lower())
        return key

    def _key_matches(self, key, nkey, target) -> bool:
        """Check whether *key* (raw) / *nkey* (normalised) matches *target*."""
        if target is None:
            return False
        if nkey == target or key == target:
            return True
        target_name = getattr(target, "name", None)
        key_name = getattr(key, "name", None)
        if target_name is not None and key_name is not None:
            if (key_name.removesuffix('_l').removesuffix('_r')
                    == target_name.removesuffix('_l').removesuffix('_r')):
                return True
        if hasattr(key, "char") and key.char:
            if pynput_keyboard.KeyCode.from_char(key.char.lower()) == target:
                return True
        return False

    def _all_modifiers_held(self) -> bool:
        """Return True when every required modifier is currently pressed."""
        return all(
            any(
                self._key_matches(p, self._normalise_key(p), m)
                for p in self._pressed_modifiers
            )
            for m in self._modifiers
        )

    def _on_key_press(self, key) -> None:
        nkey = self._normalise_key(key)

        # Escape always stops hands-free recording
        if self._hands_free and self._recording:
            if getattr(key, "name", None) == "esc" or getattr(nkey, "name", None) == "esc":
                debug_log("hands-free stopped via Escape", "dictation")
                self._stop_recording()
                return

        # Track modifiers currently held
        if any(self._key_matches(key, nkey, m) for m in self._modifiers):
            self._pressed_modifiers.add(nkey if nkey in self._modifiers else key)

        # In hands-free mode, hotkey press stops recording
        if self._hands_free and self._recording:
            mods_held = self._all_modifiers_held()
            if self._trigger is not None:
                if mods_held and self._key_matches(key, nkey, self._trigger):
                    debug_log("hands-free stopped via hotkey", "dictation")
                    self._stop_recording()
                    return
            elif mods_held and len(self._pressed_modifiers) >= len(self._modifiers):
                debug_log("hands-free stopped via hotkey", "dictation")
                self._stop_recording()
                return

        # Check activation condition
        if not self._recording and not self._paste_in_progress:
            mods_held = self._all_modifiers_held()

            if self._trigger is not None:
                trigger_match = self._key_matches(key, nkey, self._trigger)
                if mods_held and trigger_match:
                    self._start_recording()
            else:
                if mods_held and len(self._pressed_modifiers) >= len(self._modifiers):
                    self._start_recording()

    def _on_key_release(self, key) -> None:
        nkey = self._normalise_key(key)

        # Remove from pressed set
        self._pressed_modifiers.discard(nkey)
        self._pressed_modifiers.discard(key)
        for m in list(self._pressed_modifiers):
            if getattr(m, "name", None) == getattr(key, "name", None):
                self._pressed_modifiers.discard(m)

        # In hands-free mode, key release does NOT stop recording
        if self._hands_free:
            return

        # Hold-to-dictate ends when the trigger or a required modifier is released.
        if self._recording:
            trigger_released = self._key_matches(key, nkey, self._trigger)
            modifier_released = any(
                self._key_matches(key, nkey, m) for m in self._modifiers
            )
            if trigger_released or (modifier_released and not self._all_modifiers_held()):
                # Check for double-tap: if released quickly, transition to hands-free
                now = time.monotonic()
                hold_duration = now - self._record_start_time
                if hold_duration < self._double_tap_window:
                    pending_tap = self._pending_tap
                    if pending_tap is not None and now - pending_tap[1] < self._double_tap_window:
                        # Double-tap detected → switch to hands-free
                        self._hands_free = True
                        debug_log("hands-free mode activated (double-tap)", "dictation")
                        self._pending_tap = None
                        return
                    # First quick tap — stop recording but remember the time
                    self._pending_tap = (self._session, now)
                else:
                    self._pending_tap = None
                self._stop_recording()

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def _start_recording(self) -> None:
        # Flip state only, then hand the heavy work (device query, stream
        # open/start, beep) to a worker thread. This runs on the pynput
        # hook thread: Windows silently unhooks callbacks that take too
        # long, and opening PortAudio streams there raced the listener's
        # audio threads into a native abort (#462).
        with self._lock:
            if self._stopped or self._recording:
                return
            self._record_start_time = time.monotonic()
            self._recording = True
            self._session += 1
            token = self._session

        threading.Thread(
            target=self._begin_recording, args=(token,), daemon=True
        ).start()

    def _abandon_session(self, token: int) -> bool:
        """Retire a failed capture and any pending tap it owns.

        Return True when this worker also ends active capture and owns the
        end callback.
        """
        with self._lock:
            if self._session == token or (
                self._pending_tap is not None and self._pending_tap[0] == token
            ):
                self._pending_tap = None
            if self._session != token or not self._recording:
                return False
            self._recording = False
            self._hands_free = False
            self._audio_frames = []
            self._stream_start_result = None
            return True

    def _notify_session(self, token: int, phase: str) -> None:
        """Deliver a lifecycle notification atomically with session ownership."""
        with self._lock:
            if self._session != token or (phase == 'recording' and not self._recording):
                debug_log("dictation lifecycle notification superseded", "dictation")
                return
            callback = {
                'recording': self._on_dictation_start,
                'processing': self._on_dictation_processing_start,
                'idle': self._on_dictation_end,
            }[phase]
            self._lifecycle_active = phase != 'idle'
            if callback:
                try:
                    callback()
                except Exception as exc:
                    debug_log(f"dictation lifecycle callback error: {exc}", "dictation")

    def _begin_recording(self, token: int) -> None:
        """Worker: open the audio stream and start capturing."""
        # Check Whisper readiness
        model = self._whisper_model_ref()
        backend = self._whisper_backend_ref()
        if model is None and backend != "mlx":
            notify_idle = self._abandon_session(token)
            debug_log("whisper model not loaded — dictation skipped", "dictation")
            if notify_idle:
                self._notify_session(token, 'idle')
            return

        # Bail early if the press was already released/superseded while the
        # worker was starting up — avoids firing callbacks for a dead press.
        with self._lock:
            if self._session != token or not self._recording:
                return
            self._audio_frames = []

        debug_log("dictation recording started", "dictation")

        # Notify listeners (face state, pause main listener).
        self._notify_session(token, 'recording')

        # Play start beep
        _play_beep(_get_start_beep())

        # Prefer the device's native rate for dictation. The capture helper
        # negotiates channel counts and other supported rates on that input.
        try:
            stream_kwargs = resolve_input_device(sd, self._voice_device)
        except Exception as exc:
            notify_idle = self._abandon_session(token)
            print(f'  ❌ Dictation microphone unavailable: {exc}', flush=True)
            debug_log(f'failed to select dictation microphone: {exc}', 'dictation')
            if notify_idle:
                self._notify_session(token, 'idle')
            return

        # Query native sample rate
        try:
            dev_info = sd.query_devices(stream_kwargs["device"])
            native_rate = int(dev_info.get("default_samplerate", self._target_sample_rate))
        except Exception:
            native_rate = self._target_sample_rate

        try:
            with _suppress_stderr():
                stream, stream_sample_rate, channels = open_input_stream(
                    sd, native_rate, 100, stream_kwargs,
                    callback=partial(self._audio_callback, token), log_category='dictation',
                    fallback_rate=self._target_sample_rate,
                )
            debug_log(
                f'dictation stream at {stream_sample_rate} Hz, {channels} channel(s) '
                f'(resamples to {self._target_sample_rate} Hz)', 'dictation',
            )
        except Exception as exc:
            notify_idle = self._abandon_session(token)
            debug_log(f"failed to open dictation audio stream: {exc}", "dictation")
            if notify_idle:
                self._notify_session(token, 'idle')
            return

        start_result: Future[bool] = Future()
        with self._lock:
            current = self._session == token and self._recording
            if current:
                self._stream_sample_rate = stream_sample_rate
                self._stream_start_result = start_result
        if not current:
            debug_log("dictation session superseded before stream start", "dictation")
            _close_stream(stream)
            return

        try:
            with portaudio_lock:
                stream.start()
        except Exception as exc:
            notify_idle = self._abandon_session(token)
            debug_log(f"failed to start dictation audio stream: {exc}", "dictation")
            _close_stream(stream)
            start_result.set_result(False)
            if notify_idle:
                self._notify_session(token, 'idle')
            return

        # The hotkey may have been released (or pressed again, starting a
        # newer session) while the stream was opening on this worker. Only
        # the still-current session may store its stream; anything else is
        # torn down instead of leaking a live microphone capture.
        with self._lock:
            if self._session == token and self._recording:
                self._stream = stream
                stream = None
        if stream is not None:
            debug_log("dictation session superseded before stream opened — closing", "dictation")
            _close_stream(stream)
        start_result.set_result(True)

    def _audio_callback(self, token: int, indata, frames, time_info, status) -> None:
        """Accept audio only for the active recording that opened this stream."""
        if self._session != token or not self._recording:
            return
        audio = mono_capture(indata).copy()
        # Conversion stays outside the state lock. Release and session changes
        # may occur during it, so acceptance rechecks ownership under the lock.
        with self._lock:
            if self._session == token and self._recording:
                self._audio_frames.append(audio)

    def _stop_recording(self, discard: bool = False) -> None:
        # Flip state and snapshot the work queue atomically, under minimal
        # lock scope.  All heavy work (stream teardown, beep, transcribe,
        # paste) then runs off-thread so the pynput hotkey callback can
        # return immediately.  This matters on Windows: low-level keyboard
        # hooks are silently removed by the OS when a callback takes more
        # than ~5 s, which leaves pynput in an inconsistent state and can
        # segfault on the next Controller.press/release issued by the paste
        # thread (issue #184).
        with self._lock:
            if not self._recording:
                return
            self._recording = False
            self._hands_free = False
            stream = self._stream
            self._stream = None
            start_result = self._stream_start_result
            self._stream_start_result = None
            audio_frames = self._audio_frames
            self._audio_frames = []
            start_time = self._record_start_time
            stream_sample_rate = self._stream_sample_rate
            token = self._session

        if discard:
            # Shutdown path — tear down synchronously so the caller knows
            # everything is finished before the engine is gone.
            _close_stream(stream)
            self._notify_session(token, 'idle')
            return

        def finalise(result: Optional[Future[bool]] = None) -> None:
            frames = audio_frames if result is None or result.result() else []
            threading.Thread(
                target=self._finalise_and_transcribe,
                args=(stream, frames, start_time, stream_sample_rate, token),
                daemon=True,
            ).start()

        # A callback can deliver audio before native startup returns.
        # Let that startup settle its own release without waiting on the key hook.
        if audio_frames and stream is None and start_result is not None:
            start_result.add_done_callback(finalise)
        else:
            finalise()

    def _finalise_and_transcribe(
        self,
        stream: Any,
        audio_frames: list,
        start_time: float,
        stream_sample_rate: int,
        token: int,
    ) -> None:
        """Finalise captured audio and notify only its owning session.

        Stream teardown, beeps, transcription and paste run off the hotkey
        thread. The completion notification also covers teardown failures.
        """
        try:
            _close_stream(stream)
            _play_beep(_get_stop_beep())
            duration = time.monotonic() - start_time
            debug_log(f"dictation recording stopped ({duration:.1f}s)", "dictation")
            self._notify_session(token, 'processing')
            self._transcribe_and_paste(audio_frames, stream_sample_rate)
        except Exception as exc:
            debug_log(f"dictation finalise error: {exc}", "dictation")
        finally:
            self._notify_session(token, 'idle')

    # ------------------------------------------------------------------
    # Transcription & paste
    # ------------------------------------------------------------------

    def _transcribe_and_paste(self, frames: list, stream_sample_rate: int) -> None:
        try:
            if not frames:
                debug_log("no audio frames captured", "dictation")
                return

            audio = np.concatenate(frames)

            # Resample to target rate if stream ran at a different rate
            if stream_sample_rate != self._target_sample_rate:
                audio = _resample(audio, stream_sample_rate, self._target_sample_rate)

            # Require at least 0.3s of audio
            if len(audio) < self._target_sample_rate * 0.3:
                debug_log("audio too short for transcription", "dictation")
                return

            text = self._transcribe(audio)

            # Apply custom dictionary corrections
            if text and self._custom_dictionary:
                text = _apply_custom_dictionary(text, self._custom_dictionary)

            # LLM-based filler word removal
            if text and self._filler_removal:
                text = _llm_clean_dictation(text, self._cfg, model=self._chat_model, thinking=self._thinking)

            if text:
                duration = len(audio) / self._target_sample_rate
                debug_log(f"dictation result: {text!r}", "dictation")
                self._paste_in_progress = True
                try:
                    _clipboard_paste(text)
                finally:
                    self._paste_in_progress = False
                # Persist to history
                try:
                    entry = self.history.add(text, duration=duration)
                except HistoryUpdateError:
                    debug_log("dictation history save failed; result not recorded", "dictation")
                    print("  ⚠️ Dictation could not be saved to history.", flush=True)
                    return
                if self._on_dictation_result:
                    try:
                        self._on_dictation_result(entry)
                    except Exception:
                        pass
            else:
                debug_log("empty transcription — no paste", "dictation")
        except Exception as exc:
            debug_log(f"dictation transcribe/paste error: {exc}", "dictation")

    def _transcribe(self, audio) -> str:
        """Transcribe audio using the shared Whisper model."""
        with self._transcribe_lock:
            backend = self._whisper_backend_ref()
            model = self._whisper_model_ref()
            if backend == "mlx":
                return self._transcribe_mlx(audio)
            elif model is not None:
                return self._transcribe_faster_whisper(model, audio)
            else:
                debug_log("no whisper model available", "dictation")
                return ""

    def _transcribe_mlx(self, audio) -> str:
        repo = self._mlx_repo_ref()
        if not repo:
            return ""
        try:
            import mlx_whisper
            result = mlx_whisper.transcribe(audio, path_or_hf_repo=repo, language=None)
            text = result.get("text", "").strip() if isinstance(result, dict) else ""
            return text
        except Exception as exc:
            debug_log(f"MLX transcription error: {exc}", "dictation")
            return ""

    def _transcribe_faster_whisper(self, model, audio) -> str:
        try:
            try:
                segments, _info = model.transcribe(audio, language=None, vad_filter=False)
            except TypeError:
                segments, _info = model.transcribe(audio, language=None)
            return " ".join(seg.text for seg in segments).strip()
        except Exception as exc:
            debug_log(f"faster-whisper transcription error: {exc}", "dictation")
            return ""
