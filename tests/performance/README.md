# Performance tests

The manual Ollama harness measures model round trips and per-context reply
pipeline calls. It is excluded from the default pytest run.

```bash
pytest tests/performance/ -v -m performance -s
```

Availability is checked only when selected benchmarks run. Importing or
collecting the harness does not contact the model server. Benchmarks skip when
the configured model is unavailable. The check uses Jarvis's local HTTP
transport and contacts the configured endpoint without following redirects.
Skip messages identify the model without displaying the configured endpoint or
its credentials. Set these variables before running it:

| Variable | Default | Purpose |
|----------|---------|---------|
| `JARVIS_PERF_OLLAMA_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `JARVIS_PERF_MODEL` | `gemma4:e2b` | Installed model |
| `JARVIS_PERF_RUNS` | `3` | Measured repetitions per query |
| `JARVIS_PERF_REPORT_DIR` | `tests/performance/reports/` | JSON output directory |

The micro-benchmark includes a warmup call. Pipeline runs use three small queries.
Three repetitions provide smoke evidence; sample p50/p95 values do not establish
stable tail latency. More repetitions help assess variability.

`TimingRecorder` measures Ollama and OpenAI-compatible backend methods, including
existing instances, factory-created instances and function-style helpers. It
counts a nested backend implementation once per outer operation, while retaining
separate concurrent requests. Reports keep empty results and exceptions alongside
returned text or tool-call responses. A `response` outcome describes transport
content, not a correct answer or successful tool execution.

Durations cover each complete backend operation. Their sum can include overlapping
requests and is not pipeline wall time, time to first token or time to first audio.
Reports contain context, model, provider, prompt/response sizes and outcome counts.
They do not contain prompt or response text.

Benchmarks fail for empty model samples, raised requests or empty pipeline
answers. JSON reports retain observed calls and their outcomes on failure;
exceptions keep their original type. Reports mark completed/failed runs and
record the exception class without its potentially private message. A report-write
failure preserves an existing request exception and is diagnosed by class only;
it fails a completed run. Call counts and timing-shape checks still apply to
usable runs.

Unknown callers appear as `other:<qualname>`. Keep `_CALLER_TO_CONTEXT` in
`timing_recorder.py` aligned with `docs/llm_contexts.md` when contexts change.
Reports are git-ignored.

## Spoken reply latency

Set `JARVIS_PERF_PIPER_MODEL_PATH` to a local English eSpeak Piper `.onnx`
voice with its companion `.onnx.json`, and run the optional spoken benchmark.

```bash
JARVIS_PERF_MODEL=gemma4:e2b JARVIS_PERF_PIPER_MODEL_PATH=/path/to/voice.onnx \
  python -m pytest tests/performance/test_pipeline_timings.py -m performance -k spoken -s
```

The timer starts immediately before sending accepted text through the spoken
reply pipeline. It stops when the virtual output receives its first non-silent
Piper buffer. It includes reply generation, spoken formatting, synthesis and
queueing. The benchmark starts the voice engine upfront. Model-server cold
loads may still affect the first reply. Synthetic English queries start each
sample with an empty conversation. Tool discovery is limited to the local
stop control, and location and external tools are disabled. The spoken
benchmark selects a temporary home before importing the runtime, uses an in-memory
diary and an isolated graph path, and uses Jarvis's default router, planner and
chat deadlines.
This is a playback-buffer measurement.
It excludes microphone capture, transcription and physical output latency.

The `spoken-*.json` report includes the selected chat model, voice basename,
mean, p50 and p95 of completed samples, plus individual timings and outcomes.
Empty replies, silent synthesis and failed speech fail the benchmark and keep
their outcome in the report. Delivery outcomes and response correctness are
measured by separate benchmarks. The output buffer is drained in memory. The
benchmark neither opens an audio device nor saves generated audio.
