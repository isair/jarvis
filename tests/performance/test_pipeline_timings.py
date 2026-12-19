"""⏱️ Performance: time each LLM context in the reply pipeline.

Runs ``run_reply_engine`` N times against a live Ollama with a fixed tiny
prompt, records per-context timings via the monkey-patching recorder, and
asserts a few relative-shape invariants so the test fails when the pipeline
shape drifts (for example, tool routing costs more than the main turn).

Also includes a micro-benchmark that calls each configured model with a
tiny fixed prompt, giving a hardware baseline to diff against.

Run manually:
    pytest tests/performance/ -v -m performance -s

Requires:
    - Ollama reachable at http://localhost:11434
    - ``gemma4:e2b`` pulled (or override via env var)

The test is skipped automatically if Ollama is unreachable, so it's safe to
leave in the repo. Use ``-s`` to see the report table.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from functools import partial
import json
import os
from pathlib import Path
import statistics
from threading import Event
import time
from time import perf_counter

import pytest

from jarvis.llm import http
from jarvis.llm.model_names import missing_ollama_models
from tests.performance.timing_recorder import TimingRecorder


OLLAMA_URL = os.environ.get("JARVIS_PERF_OLLAMA_URL", "http://localhost:11434")
PERF_MODEL = os.environ.get("JARVIS_PERF_MODEL", "gemma4:e2b")
PERF_RUNS = int(os.environ.get("JARVIS_PERF_RUNS", "3"))
PERF_REPORT_DIR = Path(os.environ.get(
    "JARVIS_PERF_REPORT_DIR",
    str(Path(__file__).parent / "reports"),
))

# Tiny fixed prompts — the whole point of the baseline is to measure the
# per-call overhead and model warmup cost, not prompt-length effects.
TINY_SYSTEM = "Reply with the single word OK."
TINY_USER = "ping"

# Representative reply-pipeline queries. Keep them small and shape-diverse.
PIPELINE_QUERIES = [
    "hello",                      # pure chat, no tools needed
    "what's 2 plus 3?",           # math, one-shot
    "what time is it in Tokyo?",  # likely triggers a tool
]


def _ollama_reachable() -> bool:
    try:
        with http.get(f"{OLLAMA_URL}/api/tags", timeout=2, allow_redirects=False) as resp:
            if resp.status_code != 200:
                return False
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            return not missing_ollama_models([PERF_MODEL], models)
    except Exception:
        return False


pytestmark = pytest.mark.performance


@pytest.fixture(scope="module", autouse=True)
def require_performance_model():
    """Probe the selected local model only when benchmarks actually run."""
    if not _ollama_reachable():
        pytest.skip(f"🔌 Model {PERF_MODEL} is unavailable on the selected Ollama server")


def _make_cfg():
    from evals.helpers import MockConfig
    cfg = MockConfig()
    cfg.ollama_base_url = cfg.llm_base_url = OLLAMA_URL
    cfg.ollama_chat_model = cfg.llm_chat_model = PERF_MODEL
    cfg.llm_provider = "ollama"
    cfg.fast_model = PERF_MODEL
    # Use the model-size defaults for optional digests.
    cfg.memory_digest_enabled = None
    cfg.tool_result_digest_enabled = None
    # Force the LLM-based router so its timing shows up in the report.
    # MockConfig doesn't set this attribute, and the engine's default varies.
    cfg.tool_selection_strategy = "llm"
    return cfg


def _write_report(
    rec: TimingRecorder, name: str, *, failure_type: str | None, first_audio: _SpokenTimings | None = None,
) -> Path:
    PERF_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = PERF_REPORT_DIR / f"{name}-{stamp}.json"
    payload = {
        "name": name,
        "timestamp": stamp,
        "model": PERF_MODEL,
        "runs": PERF_RUNS,
        "status": "failed" if failure_type else "completed",
        "failure_type": failure_type,
        "summary": rec.to_dict(),
        "raw": [
            {
                "context": c.context,
                "duration_sec": round(c.duration_sec, 4),
                "model": c.model,
                "prompt_chars": c.prompt_chars,
                "response_chars": c.response_chars,
                "provider": c.provider,
                "outcome": c.outcome,
            }
            for c in rec.calls
        ],
    }
    if first_audio is not None:
        payload["first_audio"] = first_audio.to_dict()
    path.write_text(json.dumps(payload, indent=2))
    return path


@contextmanager
def _record_benchmark(name: str, title: str, *, first_audio: _SpokenTimings | None = None):
    """Write observed call metadata even when a benchmark request raises."""
    recorder = TimingRecorder()
    failure_type = None
    try:
        with recorder:
            yield recorder
    except BaseException as error:
        failure_type = type(error).__name__
        raise
    finally:
        try:
            recorder.print_report(title=title)
            path = _write_report(recorder, name, failure_type=failure_type, first_audio=first_audio)
            print(f"   📄 saved: {path}")
        except Exception as report_error:
            if failure_type is None:
                raise
            print(f"   ⚠️ Benchmark report could not be saved ({type(report_error).__name__})")


def _assert_usable_samples(recorder: TimingRecorder):
    assert recorder.calls, "⚠️ No LLM calls recorded, pipeline did not invoke the LLM"
    assert all(call.outcome == "response" for call in recorder.calls), (
        "⚠️ Benchmark contains empty or failed model samples; see the saved report"
    )


# =============================================================================
# Micro-benchmark: tiny fixed prompt per configured model
# =============================================================================


def test_micro_benchmark_tiny_prompt():
    """Baseline: how long does a single tiny round-trip to Ollama take?

    This is the floor for every context's per-call cost. If the floor moves,
    every context's total moves with it. Reported separately from the
    pipeline test so hardware drift is obvious in the numbers.
    """
    from jarvis import llm as _llm

    title = f"Micro-benchmark: tiny prompt × {PERF_RUNS + 1} on {PERF_MODEL}"
    with _record_benchmark("micro", title) as rec:
        # Warmup (first call pays weight-loading cost)
        _llm.call_llm_direct(
            base_url=OLLAMA_URL,
            chat_model=PERF_MODEL,
            system_prompt=TINY_SYSTEM,
            user_content=TINY_USER,
            timeout_sec=30.0,
        )
        # Measured runs
        for _ in range(PERF_RUNS):
            _llm.call_llm_direct(
                base_url=OLLAMA_URL,
                chat_model=PERF_MODEL,
                system_prompt=TINY_SYSTEM,
                user_content=TINY_USER,
                timeout_sec=30.0,
            )

        assert len(rec.calls) == PERF_RUNS + 1
        _assert_usable_samples(rec)


# =============================================================================
# Full pipeline: run_reply_engine × N, per-context timings
# =============================================================================


def test_pipeline_timings_by_context():
    """Run the full reply pipeline N times, record per-context timings.

    Tool routing should cost less than the main chat turn. Enrichment extraction
    uses the same model as routing.
    """
    from jarvis.memory.db import Database
    from jarvis.memory.conversation import DialogueMemory
    from jarvis.reply.engine import run_reply_engine

    cfg = _make_cfg()

    replies = []
    title = f"Pipeline timings: {len(PIPELINE_QUERIES)} queries × {PERF_RUNS} runs on {PERF_MODEL}"
    with _record_benchmark("pipeline", title) as rec:
        for query in PIPELINE_QUERIES:
            db = Database(":memory:", sqlite_vss_path=None)
            dlg = DialogueMemory(inactivity_timeout=300, max_interactions=20)
            try:
                for _ in range(PERF_RUNS):
                    replies.append(run_reply_engine(db, cfg, None, query, dlg))
            finally:
                db.close()

        _assert_usable_samples(rec)
        assert replies and all(isinstance(reply, str) and reply.strip() for reply in replies), (
            "⚠️ Benchmark pipeline produced an empty answer; see the saved report"
        )

        # Surface unmapped callers so new contexts show up in review.
        other = [c for c in rec.calls if c.context.startswith("other:")]
        if other:
            unmapped = sorted({c.context for c in other})
            print(f"   ⚠️  unmapped callers (add to _CALLER_TO_CONTEXT): {unmapped}")

        # Shape invariants
        main_p50 = rec.p50("main_chat_turn")
        if main_p50 > 0:
            router_p50 = rec.p50("tool_router")
            if router_p50 > 0:
                assert router_p50 <= main_p50 * 1.5, (
                    f"tool router p50 ({router_p50:.2f}s) exceeds main chat turn p50 "
                    f"({main_p50:.2f}s) by >50%, router should be cheaper"
                )

        # Locking in the demotion: enrichment extractor must use the router chain.
        enrich_calls = [c for c in rec.calls if c.context == "enrichment_extract"]
        router_calls = [c for c in rec.calls if c.context == "tool_router"]
        if enrich_calls and router_calls:
            enrich_models = {c.model for c in enrich_calls}
            router_models = {c.model for c in router_calls}
            assert enrich_models == router_models, (
                f"enrichment extractor should share the router model chain "
                f"(enrichment={enrich_models}, router={router_models})"
            )


@pytest.fixture
def performance_voice_path():
    configured = os.environ.get("JARVIS_PERF_PIPER_MODEL_PATH")
    if not configured:
        pytest.skip("🔊 Set JARVIS_PERF_PIPER_MODEL_PATH to benchmark spoken replies")
    voice = Path(configured).expanduser()
    if not voice.is_file() or not Path(f"{voice}.json").is_file():
        pytest.skip("🔊 The benchmark needs a local Piper voice and its companion JSON")
    return voice


def _validate_benchmark_voice(voice: Path) -> None:
    """Require the local eSpeak path for the English benchmark prompts."""
    try:
        config = json.loads(Path(f"{voice}.json").read_text())
        phonemiser = config.get("phoneme_type", "espeak")
        language = config["espeak"]["voice"].lower().split("-", 1)[0]
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        raise ValueError("🔊 A valid English eSpeak Piper voice is required") from None
    if phonemiser != "espeak" or language != "en":
        raise ValueError("🔊 A valid English eSpeak Piper voice is required")


@dataclass
class _SpokenSample:
    started_at: float
    first_audio_sec: float | None = None
    outcome: str = "reply_failed"


@dataclass
class _SpokenTimings:
    voice: str
    samples: list[_SpokenSample] = field(default_factory=list)

    def observe_audio(self, buffer) -> None:
        sample = self.samples[-1]
        if sample.first_audio_sec is None and buffer.any():
            sample.first_audio_sec = perf_counter() - sample.started_at

    def to_dict(self) -> dict:
        completed = [sample.first_audio_sec for sample in self.samples
                     if sample.outcome == "completed" and sample.first_audio_sec is not None]
        if len(completed) > 1:
            p95 = statistics.quantiles(completed, n=100, method="inclusive")[94]
        else:
            p95 = completed[0] if completed else None
        return {
            "voice": self.voice,
            "mean_sec": statistics.mean(completed) if completed else None,
            "p50_sec": statistics.median(completed) if completed else None,
            "p95_sec": p95,
            "samples": [{"outcome": sample.outcome, "first_audio_sec": sample.first_audio_sec}
                        for sample in self.samples],
        }


def _install_virtual_piper_output(monkeypatch, timings: _SpokenTimings) -> None:
    """Drain real Piper buffers in memory without opening an audio device."""
    import numpy as np
    import sounddevice

    class VirtualOutput:
        def __init__(self, *, samplerate, channels, dtype, blocksize, callback):
            self.active = False
            self.callback = callback
            self.buffer = np.zeros((blocksize, channels), dtype=dtype)
            self.block_limit = (samplerate * 120 + blocksize - 1) // blocksize

        def start(self):
            self.active = True
            for _ in range(self.block_limit):
                try:
                    self.callback(self.buffer, len(self.buffer), None, None)
                except sounddevice.CallbackAbort:
                    break
                except sounddevice.CallbackStop:
                    timings.observe_audio(self.buffer)
                    break
                timings.observe_audio(self.buffer)
            else:
                raise RuntimeError("Virtual playback exceeded two minutes of audio")
            self.active = False

        def close(self):
            self.active = False

        abort = close

    monkeypatch.setattr(sounddevice, "OutputStream", VirtualOutput)


def test_spoken_pipeline_timings(performance_voice_path, monkeypatch, tmp_path):
    """Measure dispatch through spoken rendering to Piper's first audible buffer."""
    home = tmp_path / "benchmark-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    from jarvis import activity
    from jarvis.config import get_default_config
    from jarvis.memory.conversation import DialogueMemory
    from jarvis.memory.db import Database
    from jarvis.output import tts
    from jarvis.reply import engine
    from jarvis.tools import registry

    timings = _SpokenTimings(performance_voice_path.stem)
    _install_virtual_piper_output(monkeypatch, timings)
    monkeypatch.setattr(activity, "_get_jarvis_state_file", lambda: str(tmp_path / "spoken-activity"))
    monkeypatch.setattr(activity, "_jarvis_state_instance", None)

    # Initial routing, tool discovery and execution share the benchmark catalogue.
    local_tools = {name: registry.BUILTIN_TOOLS[name] for name in ("stop", "toolSearchTool")}
    monkeypatch.setattr(registry, "BUILTIN_TOOLS", local_tools)
    monkeypatch.setattr(engine, "BUILTIN_TOOLS", local_tools)

    def missing_voice(*args, **kwargs):
        raise FileNotFoundError("The benchmark requires its local Piper voice")

    monkeypatch.setattr(tts, "_download_piper_voice", missing_voice)
    cfg = _make_cfg()
    cfg.db_path = str(tmp_path / "graph.db")
    shipped_settings = get_default_config()
    cfg.llm_tools_timeout_sec = shipped_settings["llm_tools_timeout_sec"]
    cfg.planner_timeout_sec = shipped_settings["planner_timeout_sec"]
    cfg.llm_chat_timeout_sec = shipped_settings["llm_chat_timeout_sec"]
    cfg.mcps = {}
    cfg.skills_enabled = False
    cfg.location_enabled = False
    speech = tts.PiperTTS(model_path=str(performance_voice_path))
    queries = ("hello", "what's 2 plus 3?", "name the first three planets from the Sun")
    title = f"Spoken reply timings: {len(queries)} queries × {PERF_RUNS} runs on {PERF_MODEL}"
    with _record_benchmark("spoken", title, first_audio=timings) as rec:
        _validate_benchmark_voice(performance_voice_path)
        try:
            speech.start()
            assert speech.enabled, "🔊 Piper could not load the configured benchmark voice"
            for query in queries:
                for _ in range(PERF_RUNS):
                    with closing(Database(":memory:", sqlite_vss_path=None)) as db:
                        dialogue = DialogueMemory(inactivity_timeout=300, max_interactions=20)
                        reply = partial(engine.run_reply_engine, db, cfg, None, query, dialogue,
                                        language="en", quiet=True, spoken_output=True)
                        _measure_spoken_reply(reply, speech, timings)
            _assert_usable_samples(rec)
        finally:
            speech.stop()
            worker = speech._thread
            assert worker is None or not worker.is_alive(), "🔊 Benchmark speech worker did not exit"


def _measure_spoken_reply(request_reply, speech, timings: _SpokenTimings):
    finished = Event()
    terminal = []

    def complete(outcome):
        terminal.append(outcome)
        finished.set()

    sample = _SpokenSample(started_at=perf_counter())
    timings.samples.append(sample)
    reply = request_reply()
    if not isinstance(reply, str) or not reply.strip():
        sample.outcome = "empty_reply"
        raise AssertionError("⚠️ Benchmark produced an empty spoken reply")

    sample.outcome = "submission_failed"
    request = speech.speak(reply, terminal_callback=complete)
    if not finished.wait(timeout=120):
        sample.outcome = "timed_out"
        request.cancel()
        raise AssertionError("🔊 Benchmark speech did not finish")
    sample.outcome = terminal[0]
    assert sample.outcome == "completed", f"🔊 Benchmark speech ended with {sample.outcome}"
    if sample.first_audio_sec is None:
        sample.outcome = "silent"
        raise AssertionError("🔊 Benchmark produced no audible samples")
