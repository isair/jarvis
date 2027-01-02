"""Local TinyASR inference. The listener serialises access with dictation."""

import ctypes as c
import gzip
import json
import platform
import unicodedata
import weakref
from pathlib import Path

import numpy as np


def spoken_labels(reply, labels):
    """Limit context to whole active names in the tail of the completed reply."""

    def clean(text):
        text = unicodedata.normalize("NFC", text)
        return " ".join(
            "".join(ch if ch.isalnum() or ch in "'-" else " " for ch in text).split()
        )

    names = {}
    for raw in labels:
        if raw and len(raw) <= 48:
            name = clean(raw)
            if name:
                names.setdefault(name.casefold(), name)
        if len(names) == 3:
            break
    tail = reply[-161:]
    if len(tail) > 160:
        tail = tail[1:] if tail[0].isspace() else tail.partition(" ")[2]
    words = f" {clean(tail).casefold()} "
    return tuple(name for key, name in names.items() if f" {key} " in words)


def vocabulary(labels, language, size, beam):
    if language == b"en" and size >= 16000 and beam == 4:
        return " ".join(labels).encode() or None
    return None


def active_labels():
    from jarvis.tools.builtin.timer import get_timer_manager

    return tuple(entry.label for entry in get_timer_manager().list())


edges = 700 * (10 ** (np.linspace(0, np.log10(1 + 7600 / 700), 26)) - 1)
f = np.fft.rfftfreq(512, 1 / 16000)[:, None]
filters = np.maximum(
    0,
    np.minimum(
        (f - edges[:-2]) / np.diff(edges)[:-1], (edges[2:] - f) / np.diff(edges)[1:]
    ),
)
window = np.hanning(400)


def features(x):
    # Align on the first energetic 10 ms, discarding preceding silence.
    x = np.asarray(x[:32000], dtype=float)
    energy = np.mean(np.pad(x, (160, 160 - len(x) % 160)).reshape(-1, 160) ** 2, axis=1)
    if energy.max() < 1e-10 or not np.isfinite(energy).all():
        return None
    idx = np.flatnonzero(energy > energy.max() * 0.004)[0]
    x = x[(idx - 1) * 160 :][:12800]
    x = np.pad(x, (0, 13040 - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    bands = (np.abs(np.fft.rfft(frames * window, 512)) ** 2) @ filters
    bands = np.log(np.maximum(bands / (bands.max() + 1e-25), 1e-7))
    pooled = bands.reshape(16, 5, 24).mean(axis=1)
    return np.r_[pooled.ravel(), pooled.std(0)]


_CALLBACK = c.CFUNCTYPE(
    c.c_int, c.POINTER(c.c_float), c.c_size_t, c.POINTER(c.c_int64), c.c_size_t
)


class Rejected(Exception):
    pass


class _Decoder:
    def __init__(self, lib, root, wake, *, auto):
        self.auto = auto
        self.wake = wake
        self.lib = lib
        p, s, n, u = c.c_void_p, c.c_char_p, c.c_size_t, c.c_uint32

        def bind(name, result, *args):
            fn = getattr(lib, "tinyasr_" + name)
            fn.restype, fn.argtypes = result, args
            setattr(self, name, fn)

        bind("short_candidate", s, p, p, n, c.POINTER(c.c_float))
        bind("load", p, s, n, s, n, s, n)
        bind("set_threads", None, p, u)
        bind("free", None, p)
        bind("file_new", p, p, s, u, s, n)
        bind("file_set_context", None, p, s, s, s, c.c_float)
        bind("file_push", None, p, p, n)
        bind("file_finish", None, p)
        bind("file_next", s, p)
        bind("file_free", None, p)
        self.err = c.create_string_buffer(512)

        def read(name):
            with gzip.open(root / (name + ".gz")) as f:
                return f.read()

        self.english_profile = not auto
        weights = "en-fa.tzf" if self.english_profile else "en-ru-uk.tzf"
        asr, vad = read(weights), read("silero_vad.onnx")
        self.model = self.load(asr, len(asr), vad, len(vad), self.err, 512)
        if not self.model:
            raise ValueError(self.err.value)
        self.set_threads(self.model, 4)
        self.lid = None
        # A daemon thread can still be in Rust after the bounded shutdown join.
        # Release unreachable handles normally. Leave live ones to the OS at exit.
        weakref.finalize(self, self.free, self.model).atexit = False
        lib.tinyasr_gate.argtypes = [p, _CALLBACK]
        lib.tinyasr_gate.restype = None
        self.gate = None
        self.accepted = None
        for name, result, args in [
            ("load", p, [s, n]),
            ("free", None, [p]),
            ("set_vad", c.c_int, [p, s, n]),
            ("speech", c.c_int64, [p, p, n, p]),
            ("detect", c.c_int, [p, p, n, s, s, n, p]),
        ]:
            fn = getattr(lib, "tinylid_" + name)
            fn.restype, fn.argtypes = result, args
        data = read("tinylid.bin")
        self.lid = lib.tinylid_load(data, len(data))
        if self.lid:
            weakref.finalize(self, lib.tinylid_free, self.lid).atexit = False
        if not self.lid or lib.tinylid_set_vad(self.lid, vad, len(vad)):
            raise ValueError("Language detector failed")

    def decode(self, x, labels):
        self.labels = labels
        self.language = None
        x = np.ascontiguousarray(x, dtype=np.float32)
        self.input_size = x.size
        # Supply decoder context without delaying capture or changing the speech.
        padding = (8000, 8000) if self.english_profile else (0, 3200)
        text = self._decode(np.pad(x, padding))
        if not text.strip() and 0 < x.size < 16000:
            # Retry a single short miss with extra context for Silero and TinyLID.
            text = self._decode(np.pad(x, (16000, 8000)))
        if not text.strip() and x.size:
            # Require a sustained Silero segment before retrying with greedy search.
            # Automatic selection already applies this check in tinylid_detect.
            y = np.pad(x, (0, 3200))
            if not self.auto:
                speech = np.empty_like(y)
                if (
                    self.lib.tinylid_speech(
                        self.lid, y.ctypes.data, y.size, speech.ctypes.data
                    )
                    <= 0
                ):
                    return ""
            text = self._decode(y, beam=1)
            if x.size < 16000 and not text.strip():
                return self._short_reply(x)
        return text

    def _candidates(self, x):
        y = np.pad(x, (0, 3200))
        speech = np.empty_like(y)
        if (
            self.lib.tinylid_speech(self.lid, y.ctypes.data, y.size, speech.ctypes.data)
            <= 0
        ):
            return []
        lang = b"en"
        if self.auto:
            code = c.create_string_buffer(32)
            if (
                self.lib.tinylid_detect(
                    self.lid, y.ctypes.data, y.size, b"en,ru,uk", code, 32, None
                )
                != 1
            ):
                return []
            lang = code.value
        self.language = lang.decode()
        f = self.file_new(self.model, lang, 8, self.err, 512)
        if not f:
            raise ValueError(self.err.value)
        try:
            results = []
            for pcm in (y, np.pad(x, (3200, 6400)), np.pad(x, (8000, 8000))):
                gap = c.c_float()
                raw = self.short_candidate(f, pcm.ctypes.data, pcm.size, c.byref(gap))
                if raw:
                    results.append((raw.decode().strip(' "'), gap.value))
            return results
        finally:
            self.file_free(f)

    def _short_reply(self, x):
        # Abstain if the strongest word sequence is sensitive to endpoint padding.
        choices = self._candidates(x)
        if len(choices) != 3 or sum(gap <= 1.5 for _, gap in choices) < 2:
            return ""
        keys = {
            tuple("".join(c for c in w.casefold() if c.isalnum()) for w in text.split())
            for text, _ in choices
        }
        if len(keys) != 1 or not any(next(iter(keys))):
            return ""
        return min(choices, key=lambda item: item[1])[0]

    def _decode(self, x, beam=4):
        lang = b"en"
        if self.auto:
            code = c.create_string_buffer(32)
            result = self.lib.tinylid_detect(
                self.lid, x.ctypes.data, x.size, b"en,ru,uk", code, 32, None
            )
            if result < 0:
                raise ValueError("Language detection failed")
            if result == 0:
                return ""
            lang = code.value
        self.language = lang.decode()
        hints = vocabulary(self.labels, lang, self.input_size, beam)
        f = self.file_new(self.model, lang, beam, self.err, 512)
        if not f:
            raise ValueError(self.err.value)
        parts = []

        def drain():
            while data := self.file_next(f):
                parts.extend(piece["text"] for piece in json.loads(data))

        try:
            if self.gate is not None and self.accepted is None:
                self.lib.tinyasr_gate(f, self.gate)
            self.file_set_context(f, self.wake, hints, None, 1.5)
            self.file_push(f, x.ctypes.data, x.size)
            drain()
            self.file_finish(f)
            drain()
            if self.gate is not None and self.accepted is not True:
                raise Rejected
            return " ".join(parts)
        finally:
            self.file_free(f)

    def english(self, x, choose, labels):
        x = np.ascontiguousarray(x, "f")
        power = np.mean(
            np.pad(x[:32000], (0, 160 - len(x[:32000]) % 160)).reshape(-1, 160) ** 2,
            axis=1,
        )
        self.accepted = None
        if not np.isfinite(power).all() or power.max() < 1e-10:
            return None
        # The specialist prepends 500 ms. Match the 30 ms lead of the probe.
        first = (
            int(np.flatnonzero(power > power.max() * 0.004)[0]) * 160 + 8000 - 480
        ) / 640
        errors = []

        @_CALLBACK
        def inspect(ptr, count, times, n):
            try:
                if count < 4 or not n:
                    return 0
                mapping = np.ctypeslib.as_array(times, shape=(n,))
                i = int(np.searchsorted(mapping, first - 0.5))
                rows = np.ctypeslib.as_array(ptr, shape=(count, 512))[i : i + 23]
                if len(rows) < 4:
                    return 0
                summary = np.concatenate(
                    [s.mean(0) for s in np.array_split(rows, 4)] + [rows.std(0)]
                )
                self.accepted = choose(summary)
                return int(self.accepted)
            except BaseException as error:  # noqa: BLE001 - re-raise after returning from Rust
                errors.append(error)
                return 0

        self.gate = inspect
        try:
            return self.decode(x, labels)
        except Rejected:
            if errors:
                raise errors[0]
            return None
        finally:
            self.gate = None


def load_weights(root, name, features):
    data = json.loads((root / (name + ".json")).read_text(encoding="utf-8"))
    weights = np.asarray(data, dtype=np.float32)
    if weights.shape != (features + 1,) or not np.isfinite(weights).all():
        raise ValueError("Invalid TinyASR routing weights")
    return weights


class TinyASR:
    """Route likely English commands using the first segment's encoder frames."""

    def __init__(self, wake_word):
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise OSError("The experimental runtime requires an Apple Silicon Mac")
        root = Path.home() / ".jarvis/tinyasr/v1"
        lib = c.CDLL(str(root / "decoder.dylib"))
        self.spectral = load_weights(root, "spectral", 24 * 17)
        self.general = load_weights(root, "general", 512 * 5)
        self.prefix = load_weights(root, "prefix", 512 * 5)
        wake = wake_word.encode()
        self.auto = _Decoder(lib, root, wake, auto=True)
        self.full = _Decoder(lib, root, wake, auto=False)

    def transcribe(self, audio, labels=()):
        try:
            return self._transcribe(audio, labels)
        finally:
            self.full.labels = self.auto.labels = ()

    def _transcribe(self, audio, labels):
        x = np.ascontiguousarray(audio, dtype=np.float32)
        if x.ndim != 1 or not x.size or not np.isfinite(x).all():
            return "", None
        short = len(x) < 16000
        row = None if short else features(x)
        spectral = (
            float(row @ self.spectral[:-1] + self.spectral[-1])
            if row is not None
            else float("nan")
        )
        # Twice the calibrated chat margin permits uncertain turns through the screen.
        if not np.isfinite(spectral) or spectral >= -2 * 2.396678236896693:
            pcm = np.pad(x, (0, 3200))
            code = c.create_string_buffer(32)
            if (
                self.full.lib.tinylid_detect(
                    self.full.lid,
                    pcm.ctypes.data,
                    pcm.size,
                    b"en,ru,uk",
                    code,
                    32,
                    None,
                )
                == 1
                and code.value == b"en"
            ):

                def choose(summary):
                    def positive(weights):
                        return bool(
                            np.any(weights[..., :-1] @ summary + weights[..., -1] > 0)
                        )

                    return positive(self.general) and (
                        short or positive(self.prefix) or spectral > 0
                    )

                text = self.full.english(x, choose, labels)
                if text is not None:
                    return text.strip(), "en" if text else None
        text = self.auto.decode(x, labels)
        return text.strip(), self.auto.language if text else None
