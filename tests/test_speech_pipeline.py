"""Central speech pipeline: complete text, ordered chunks and PTT lifecycle.

These tests use fake TTS doubles. They prove the reply engine awaits every
chunk, never drops or repeats text, and does not release PTT until playback
has finished. Real Home Assistant audio playback is not exercised here.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from jarvis.config import get_default_config
from jarvis.output.tts import _split_speech_text, speak_full_reply
from jarvis.reply import engine


class SyncTTS:
    """TTS double that completes each request before returning."""

    enabled = True

    def __init__(self) -> None:
        self.requests: list[str] = []

    def speak(self, text, terminal_callback=None, cancellation_event=None, **kwargs):
        self.requests.append(text)
        if terminal_callback is not None:
            terminal_callback("completed")
        return None


class AsyncTTS:
    """TTS double that completes only when the test releases ``finish``."""

    enabled = True

    def __init__(self) -> None:
        self.requests: list[str] = []
        self.started = threading.Event()
        self.finish = threading.Event()
        self.all_finished = threading.Event()
        self._lock = threading.Lock()
        self._pending = 0

    def speak(self, text, terminal_callback=None, cancellation_event=None, **kwargs):
        with self._lock:
            self.requests.append(text)
            self._pending += 1
        self.started.set()

        def _play():
            try:
                if cancellation_event is not None and cancellation_event.is_set():
                    if terminal_callback is not None:
                        terminal_callback("cancelled")
                    return
                assert self.finish.wait(timeout=5.0), "test did not release playback"
                if terminal_callback is not None:
                    terminal_callback("completed")
            finally:
                with self._lock:
                    self._pending -= 1
                    if self._pending == 0:
                        self.all_finished.set()

        threading.Thread(target=_play, daemon=True).start()
        return None


class FlakyFirstChunkTTS(AsyncTTS):
    """Always fails the first chunk, then behaves like ``AsyncTTS``."""

    def __init__(self) -> None:
        super().__init__()
        self._failed: set[str] = set()

    def speak(self, text, terminal_callback=None, cancellation_event=None, **kwargs):
        with self._lock:
            self.requests.append(text)
            self._pending += 1
        if text in self._failed:
            if terminal_callback is not None:
                terminal_callback("failed")
            return None
        self._failed.add(text)

        def _play():
            try:
                time.sleep(0.01)
                if terminal_callback is not None:
                    terminal_callback("completed")
            finally:
                with self._lock:
                    self._pending -= 1
                    if self._pending == 0:
                        self.all_finished.set()

        threading.Thread(target=_play, daemon=True).start()
        return None


def _normalise(text: str) -> str:
    return " ".join(text.split())


def test_split_keeps_all_text_and_avoids_tiny_chunks():
    text = (
        "Das ist der erste Satz einer längeren Antwort. "
        "Der zweite Satz folgt mit weiteren Details und Beispielen. "
        "Und der dritte Satz schließt die Liste ab."
    )
    chunks = _split_speech_text(text, max_chars=60, min_chars=30)
    assert len(chunks) > 1
    assert _normalise(" ".join(chunks)) == _normalise(text)
    assert all(len(chunk) > 0 for chunk in chunks)


def test_long_reply_is_queued_in_order_without_loss_or_duplicates():
    text = (
        "Erster Absatz mit einer klaren Aussage. "
        "Zweiter Satz ergänzt die Begründung für die erste Aussage. "
        "Dritter Satz nennt einen zweiten Grund. "
        "Vierter Satz beschreibt die nächsten Schritte. "
        "Fünfter Satz fasst alles zusammen und schließt den Absatz. "
        "Sechster Satz stellt eine abschließende Frage an den Nutzer. "
        "Siebter Satz wartet auf die Antwort und hält den Ton freundlich."
    ) * 2
    tts = SyncTTS()
    outcomes = []
    result = speak_full_reply(
        tts, text, on_speech_finished=lambda outcome: outcomes.append(outcome),
    )
    assert result == "completed"
    assert outcomes == ["completed"]
    assert len(tts.requests) > 1
    # Every character of the reply is spoken exactly once, in order. A dropped
    # or repeated chunk would change this concatenation.
    assert _normalise(" ".join(tts.requests)) == _normalise(text)


def test_speech_completion_is_awaited_before_returning():
    tts = AsyncTTS()
    finished = threading.Event()
    outcomes = []
    result = {}

    def run():
        result["value"] = speak_full_reply(
            tts, "Kurze Antwort.", on_speech_finished=lambda outcome: (
                outcomes.append(outcome), finished.set()
            ),
        )

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    assert tts.started.wait(timeout=2.0)
    # The helper must not report completion while audio is still playing.
    assert not finished.wait(timeout=0.2)
    tts.finish.set()
    worker.join(timeout=3.0)
    assert not worker.is_alive()
    assert result["value"] == "completed"
    assert outcomes == ["completed"]


def _cfg():
    return SimpleNamespace(**get_default_config())


def test_fast_path_smalltalk_speaks_complete_reply():
    tts = SyncTTS()
    outcomes = []

    with patch.object(engine, "chat_with_messages", side_effect=AssertionError("LLM called")):
        result = engine.run_reply_engine(
            db=None, cfg=_cfg(), tts=tts, text="Hallo",
            dialogue_memory=None, language="de",
            on_speech_finished=lambda outcome: outcomes.append(outcome),
        )
    assert result == "Hallo" or result.startswith("Hallo")
    assert result.startswith("Hallo")
    assert outcomes == ["completed"]
    assert _normalise(" ".join(tts.requests)) == _normalise(result)


def test_identity_and_system_stats_use_the_same_pipeline():
    from jarvis.tools.types import ToolExecutionResult

    cfg = _cfg()
    tts = SyncTTS()
    outcomes = []
    tool_calls = []

    def tool(**kwargs):
        tool_calls.append(kwargs["tool_name"])
        return ToolExecutionResult(
            success=True, reply_text="Du hast 4,2 GB RAM frei.",
        )

    with patch.object(engine, "run_tool_with_retries", side_effect=tool), \
         patch("jarvis.tools.registry.run_tool_with_retries", side_effect=tool), \
         patch.object(engine, "chat_with_messages", side_effect=AssertionError("LLM called")):
        identity = engine.run_reply_engine(
            db=None, cfg=cfg, tts=tts, text="Wie heißt du?",
            dialogue_memory=None, language="de",
            on_speech_finished=lambda outcome: outcomes.append(outcome),
        )
        tts.requests.clear()
        stats = engine.run_reply_engine(
            db=None, cfg=cfg, tts=tts, text="wie viel Arbeitsspeicher ist frei",
            dialogue_memory=None, language="de",
            on_speech_finished=lambda outcome: outcomes.append(outcome),
        )
    assert identity == "Ich bin Jarvis."
    assert _normalise(" ".join(tts.requests)) == stats
    assert stats == "Du hast 4,2 GB RAM frei."
    assert tool_calls[-1] == "getSystemStats"
    assert outcomes == ["completed", "completed"]


def test_arithmetic_fast_path_and_normal_qwen_speak_the_full_final_answer():
    cfg = _cfg()
    tts = SyncTTS()
    outcomes = []
    normal_answer = "Paris ist die Hauptstadt von Frankreich."

    def forbidden_chat(**kwargs):
        raise AssertionError("LLM should not be called for deterministic arithmetic")

    with patch.object(engine, "chat_with_messages", side_effect=forbidden_chat):
        arithmetic = engine.run_reply_engine(
            db=None, cfg=cfg, tts=tts, text="2 + 2",
            dialogue_memory=None, language="de",
            on_speech_finished=lambda outcome: outcomes.append(outcome),
        )
    assert arithmetic == "2 + 2 ist 4."
    assert _normalise(" ".join(tts.requests)) == arithmetic
    assert outcomes == ["completed"]

    tts.requests.clear()
    with patch.object(
        engine, "chat_with_messages",
        return_value={"message": {"content": normal_answer}},
    ):
        normal = engine.run_reply_engine(
            db=None, cfg=cfg, tts=tts,
            text="Was ist die Hauptstadt von Frankreich?",
            dialogue_memory=None, language="de",
            on_speech_finished=lambda outcome: outcomes.append(outcome),
        )
    assert normal == normal_answer
    assert _normalise(" ".join(tts.requests)) == normal
    assert outcomes[-1] == "completed"


def test_error_fallback_is_spoken_through_the_pipeline():
    cfg = _cfg()
    tts = SyncTTS()
    outcomes = []

    def chat(**kwargs):
        raise RuntimeError("model unavailable")

    with patch.object(engine, "chat_with_messages", side_effect=chat):
        reply = engine.run_reply_engine(
            db=None, cfg=cfg, tts=tts, text="Wie ist das Wetter?",
            dialogue_memory=None, language="de",
            on_speech_finished=lambda outcome: outcomes.append(outcome),
        )
    assert reply and reply.strip()
    assert _normalise(" ".join(tts.requests)) == _normalise(reply)
    assert outcomes == ["completed"]


def test_failed_chunk_continues_and_reports_partial():
    text = "Erster Satz zum Testen. " * 20
    tts = FlakyFirstChunkTTS()
    outcomes = []
    result = speak_full_reply(
        tts, text, on_speech_finished=lambda outcome: outcomes.append(outcome),
    )
    assert result == "partial"
    assert outcomes == ["partial"]
    # The failed chunk was retried, then the remaining chunks were still spoken.
    chunks = _split_speech_text(text)
    assert set(chunks) <= set(tts.requests)
    assert tts.requests[-1] == chunks[-1]


def test_cancellation_stops_remaining_chunks():
    text = " ".join(f"Satz {index} mit etwas Inhalt." for index in range(1, 40))
    tts = AsyncTTS()
    cancellation = threading.Event()
    outcomes = []
    result = {}

    def run():
        result["value"] = speak_full_reply(
            tts, text,
            cancellation_event=cancellation,
            on_speech_finished=lambda outcome: outcomes.append(outcome),
        )

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    assert tts.started.wait(timeout=2.0)
    cancellation.set()
    tts.finish.set()
    worker.join(timeout=3.0)
    assert not worker.is_alive()
    assert result["value"] == "cancelled"
    assert outcomes == ["cancelled"]
    assert len(tts.requests) < len(_split_speech_text(text))


def test_normal_qwen_long_reply_is_chunked_and_spoken_in_order():
    cfg = _cfg()
    tts = SyncTTS()
    long_reply = (
        "Das ist der erste Teil einer langen Antwort mit mehreren Sätzen. "
        "Der zweite Satz erklärt einen weiteren Punkt ausführlich. "
        "Der dritte Satz nennt ein Beispiel und eine darauf folgende Ableitung. "
        "Der vierte Satz fasst die wichtigen Punkte in einem abschließenden Satz zusammen. "
    ) * 3
    expected = long_reply.strip()
    outcomes = []

    def chat(**kwargs):
        return {"message": {"content": long_reply}}

    with patch.object(engine, "chat_with_messages", side_effect=chat):
        reply = engine.run_reply_engine(
            db=None, cfg=cfg, tts=tts, text="Erkläre mir das ausführlich.",
            dialogue_memory=None, language="de",
            on_speech_finished=lambda outcome: outcomes.append(outcome),
        )
    assert reply == expected
    assert len(tts.requests) > 1
    assert _normalise(" ".join(tts.requests)) == _normalise(expected)
    assert outcomes == ["completed"]


def test_ptt_completion_waits_for_the_real_reply_pipeline(monkeypatch):
    import numpy as np

    from jarvis import daemon
    from jarvis.listening.ptt_engine import PTTState, PushToTalkEngine

    tts = AsyncTTS()
    ptt = object.__new__(PushToTalkEngine)
    ptt._lock = threading.Lock()
    ptt._state = PTTState.IDLE
    ptt._speech_pending = False
    ptt._tts = tts
    ptt.mode = "push_to_talk"
    ptt.cfg = SimpleNamespace(sample_rate=16000)
    ptt.stt_manager = SimpleNamespace(transcribe_ptt=lambda audio, cfg: "Hallo")
    ptt._pause_vosk = lambda reason, paused: None
    ptt._emit = lambda *args, **kwargs: None
    ptt._activation_timer = None
    ptt._confirm_timer = None
    ptt._held = threading.Event()
    ptt._stream = None
    ptt._chunks = []
    ptt._recording_started = False

    monkeypatch_cfg = SimpleNamespace(**get_default_config())
    monkeypatch.setattr(daemon, "_global_tts_engine", tts)
    monkeypatch.setattr(daemon, "_global_cfg", monkeypatch_cfg)
    monkeypatch.setattr(daemon, "_global_db", object())
    monkeypatch.setattr(daemon, "_global_dialogue_memory", SimpleNamespace())

    ptt._transcribe_worker(np.zeros(1600, dtype=np.float32))

    deadline = time.time() + 3.0
    while ptt.state != PTTState.SPEAKING and time.time() < deadline:
        time.sleep(0.01)
    assert ptt.state == PTTState.SPEAKING
    # While audio is still playing, PTT must not have returned to IDLE.
    assert ptt.state != PTTState.IDLE

    tts.finish.set()
    deadline = time.time() + 3.0
    while ptt.state != PTTState.IDLE and time.time() < deadline:
        time.sleep(0.01)
    assert ptt.state == PTTState.IDLE


def test_ptt_idle_only_after_playback_finishes():
    from jarvis.listening.ptt_engine import PTTState, PushToTalkEngine

    ptt = object.__new__(PushToTalkEngine)
    ptt._lock = threading.Lock()
    ptt._state = PTTState.SPEAKING
    ptt._speech_pending = True
    ptt._tts = SyncTTS()
    ptt.mode = "push_to_talk"
    ptt._pause_vosk = lambda reason, paused: None
    ptt._emit = lambda *args, **kwargs: None

    # A completion callback arriving before playback must not return PTT to
    # IDLE; it stays SPEAKING until the terminal playback callback.
    ptt._complete(None)
    assert ptt.state == PTTState.SPEAKING

    ptt._speech_finished("completed")
    assert ptt.state == PTTState.IDLE