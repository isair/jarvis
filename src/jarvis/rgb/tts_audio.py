"""TTS audio envelopes for the RGB visualizer.

The RGB visualizer must reflect the actual Jarvis TTS signal, not the
system output. These helpers compute a normalized RMS envelope from the
audio that a TTS engine is about to play (or is playing), so the RGB
manager can update brightness in real time without capturing the desktop.
"""
from __future__ import annotations

import array
import math
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Iterable, Optional, Sequence

FRAME_MS = 50
_FULL_SCALE = 32768.0


def _normalize_samples(samples: Sequence[float]) -> list[float]:
    """Return samples normalized to roughly -1..1.

    Integer 16-bit input is divided by 32768; floating-point input is
    assumed to already be in that range.
    """
    if not samples:
        return []
    peak = max(abs(float(sample)) for sample in samples)
    if peak > 1.5:
        return [float(sample) / _FULL_SCALE for sample in samples]
    return [float(sample) for sample in samples]


def rms_envelope(samples: Sequence[float], sample_rate: int,
                 frame_ms: int = FRAME_MS) -> list[float]:
    """Compute a 0..1 RMS envelope with the given frame size.

    Stereo/multichannel input is reduced by averaging all channels per frame.
    """
    if sample_rate <= 0 or not samples:
        return []
    values = _normalize_samples(samples)
    frame_samples = max(1, int(sample_rate * frame_ms / 1000.0))
    envelope: list[float] = []
    for start in range(0, len(values), frame_samples):
        chunk = values[start:start + frame_samples]
        if not chunk:
            continue
        sum_sq = sum(sample * sample for sample in chunk)
        rms = math.sqrt(sum_sq / len(chunk))
        envelope.append(max(0.0, min(1.0, rms)))
    return envelope


def envelope_from_wav(path: str | Path) -> Optional[list[float]]:
    """Read a WAV file and compute its RMS envelope (any supported format)."""
    try:
        with wave.open(str(path), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            raw = wav_file.readframes(wav_file.getnframes())
    except (OSError, wave.Error):
        return None

    if sample_width == 2:
        samples = array.array("h")
        samples.frombytes(raw)
        if channels > 1:
            # Interleaved s16: average channel pairs per frame.
            values: list[float] = []
            for index in range(0, len(samples) - channels + 1, channels):
                values.append(sum(samples[index:index + channels]) / channels)
            samples_array = values
        else:
            samples_array = list(samples)
        return rms_envelope(samples_array, sample_rate)
    if sample_width == 4:
        samples = array.array("i")
        samples.frombytes(raw)
        if channels > 1:
            values = [
                sum(samples[index:index + channels]) / channels
                for index in range(0, len(samples) - channels + 1, channels)
            ]
            samples_array = values
        else:
            samples_array = list(samples)
        return rms_envelope(samples_array, sample_rate)
    return None


def decode_mp3(path: str | Path) -> tuple[list[float], int] | None:
    """Decode MP3 to normalized float samples at 44.1 kHz.

    Returns (samples, sample_rate) or None when mpg123 is unavailable or
    decoding fails. The returned samples are suitable for rms_envelope().
    """
    player = shutil.which("mpg123")
    if player is None:
        return None
    try:
        result = subprocess.run(
            [player, "-q", "-s", "-r", "44100", str(path)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if not result.stdout or len(result.stdout) % 2:
        return None
    samples = array.array("h")
    samples.frombytes(result.stdout)
    if not samples:
        return None
    return [float(sample) / _FULL_SCALE for sample in samples], 44100


def envelope_from_mp3(path: str | Path) -> Optional[list[float]]:
    """Decode an MP3 to 16-bit PCM with mpg123 and compute its envelope."""
    decoded = decode_mp3(path)
    if decoded is None:
        return None
    samples, _sample_rate = decoded
    return rms_envelope(samples, 44100)


def level_at(envelope: Sequence[float], duration: float, elapsed: float) -> float:
    """Sample an envelope at a playback position, clamped to the duration."""
    if not envelope:
        return 0.0
    if duration <= 0:
        return float(envelope[-1])
    position = max(0.0, min(elapsed, duration)) / duration
    index = int(position * len(envelope))
    index = max(0, min(index, len(envelope) - 1))
    return float(envelope[index])