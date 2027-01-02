"""Benchmarks reject unusable samples and retain private failure metadata."""

import builtins
import importlib
import json
import sys

import pytest
from requests import Response
from requests.adapters import HTTPAdapter

from jarvis.llm.ollama import OllamaBackend

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures('no_network')]


@pytest.fixture
def benchmark(monkeypatch, tmp_path):
    module = importlib.import_module('tests.performance.test_pipeline_timings')
    monkeypatch.setattr(module, 'PERF_REPORT_DIR', tmp_path)
    monkeypatch.setattr(module, 'PERF_RUNS', 1)
    monkeypatch.setattr(module, 'PERF_MODEL', 'owned-sample-model')
    monkeypatch.setattr(module, 'OLLAMA_URL', 'http://owned.invalid')
    return module


@pytest.mark.parametrize('redirect', [False, True])
def test_local_model_preflight_stays_on_selected_endpoint(benchmark, monkeypatch, tmp_path, redirect):
    netrc_file = tmp_path / 'netrc'
    netrc_file.write_text('machine 127.0.0.1 login Synthetic-user password Synthetic-password\n')
    netrc_file.chmod(0o600)
    monkeypatch.setenv('NETRC', str(netrc_file))
    for name in ('HTTP_PROXY', 'http_proxy'):
        monkeypatch.setenv(name, 'http://proxy.invalid:8989')
    for name in ('NO_PROXY', 'no_proxy'):
        monkeypatch.setenv(name, '')
    monkeypatch.setattr(benchmark, 'OLLAMA_URL', 'http://127.0.0.1:4242')
    calls = []
    tags_url = f'{benchmark.OLLAMA_URL}/api/tags'

    def capture(_adapter, prepared, **options):
        calls.append((prepared.url, prepared.headers.get('Authorization'), options['proxies']))
        response = Response()
        response.url = prepared.url
        response.request = prepared
        response.status_code = 302 if redirect and prepared.url == tags_url else 200
        if response.status_code == 302:
            response.headers['Location'] = '/redirected-tags'
        response._content = json.dumps({'models': [{'name': benchmark.PERF_MODEL}]}).encode()
        response._content_consumed = True
        return response

    monkeypatch.setattr(HTTPAdapter, 'send', capture)

    assert benchmark._ollama_reachable() is not redirect
    assert calls == [(tags_url, None, {})]


@pytest.mark.parametrize('sample', [None, '', '   '])
def test_empty_micro_samples_fail_and_keep_report(benchmark, monkeypatch, sample):
    monkeypatch.setattr(OllamaBackend, 'direct', lambda *args, **kwargs: sample)
    with pytest.raises(AssertionError):
        benchmark.test_micro_benchmark_tiny_prompt()
    reports = list(benchmark.PERF_REPORT_DIR.glob('micro-*.json'))
    assert len(reports) == 1
    payload = json.loads(reports[0].read_text())
    assert payload['status'] == 'failed'
    assert payload['failure_type'] == 'AssertionError'
    assert {row['outcome'] for row in payload['raw']} == {'empty'}


def test_failed_micro_request_keeps_error_evidence(benchmark, monkeypatch):
    failure = RuntimeError('owned transport failure')
    def direct(*args, **kwargs):
        raise failure
    monkeypatch.setattr(OllamaBackend, 'direct', direct)
    with pytest.raises(RuntimeError) as raised:
        benchmark.test_micro_benchmark_tiny_prompt()
    assert raised.value is failure
    reports = list(benchmark.PERF_REPORT_DIR.glob('micro-*.json'))
    assert len(reports) == 1
    payload = json.loads(reports[0].read_text())
    assert [row['outcome'] for row in payload['raw']] == ['error']


def test_valid_micro_samples_keep_provider_and_outcome(benchmark, monkeypatch):
    monkeypatch.setattr(OllamaBackend, 'direct', lambda *args, **kwargs: 'OK')
    benchmark.test_micro_benchmark_tiny_prompt()
    payload = json.loads(next(benchmark.PERF_REPORT_DIR.glob('micro-*.json')).read_text())
    assert payload['status'] == 'completed'
    assert payload['failure_type'] is None
    assert {row['outcome'] for row in payload['raw']} == {'response'}
    assert {row['provider'] for row in payload['raw']} == {OllamaBackend.__name__}


def test_empty_pipeline_samples_fail_and_keep_report(benchmark, monkeypatch):
    from jarvis.reply import engine
    monkeypatch.setattr(OllamaBackend, 'direct', lambda *args, **kwargs: None)
    def run(db, cfg, location, query, dialogue):
        return OllamaBackend('http://owned.invalid').direct('owned model', 'system', 'user')
    monkeypatch.setattr(engine, 'run_reply_engine', run)
    with pytest.raises(AssertionError):
        benchmark.test_pipeline_timings_by_context()
    assert len(list(benchmark.PERF_REPORT_DIR.glob('pipeline-*.json'))) == 1


def test_empty_pipeline_answer_fails_even_with_returned_model_text(benchmark, monkeypatch):
    from jarvis.reply import engine
    monkeypatch.setattr(OllamaBackend, 'direct', lambda *args, **kwargs: 'intermediate response')
    def run(db, cfg, location, query, dialogue):
        OllamaBackend('http://owned.invalid').direct('owned model', 'system', 'user')
        return ''
    monkeypatch.setattr(engine, 'run_reply_engine', run)
    with pytest.raises(AssertionError):
        benchmark.test_pipeline_timings_by_context()
    reports = list(benchmark.PERF_REPORT_DIR.glob('pipeline-*.json'))
    assert len(reports) == 1
    assert json.loads(reports[0].read_text())['status'] == 'failed'


def test_failed_pipeline_keeps_error_evidence_and_closes_store(benchmark, monkeypatch):
    from jarvis.reply import engine
    stores = []
    failure = RuntimeError('owned pipeline failure')
    def direct(*args, **kwargs):
        raise failure
    def run(db, cfg, location, query, dialogue):
        stores.append(db)
        return OllamaBackend('http://owned.invalid').direct('owned model', 'system', 'user')
    monkeypatch.setattr(OllamaBackend, 'direct', direct)
    monkeypatch.setattr(engine, 'run_reply_engine', run)
    with pytest.raises(RuntimeError) as raised:
        benchmark.test_pipeline_timings_by_context()
    assert raised.value is failure
    assert len(list(benchmark.PERF_REPORT_DIR.glob('pipeline-*.json'))) == 1
    # The owned connection is closed after a failed query.
    import sqlite3
    with pytest.raises(sqlite3.ProgrammingError):
        stores[0].conn.execute('SELECT 1')


def test_valid_pipeline_remains_usable_without_retaining_answer_text(benchmark, monkeypatch):
    from jarvis.reply import engine
    answer = 'owned private answer'
    monkeypatch.setattr(OllamaBackend, 'direct', lambda *args, **kwargs: answer)
    def run(db, cfg, location, query, dialogue):
        return OllamaBackend('http://owned.invalid').direct('owned model', 'system', query)
    monkeypatch.setattr(engine, 'run_reply_engine', run)
    benchmark.test_pipeline_timings_by_context()
    report = next(benchmark.PERF_REPORT_DIR.glob('pipeline-*.json')).read_text()
    assert json.loads(report)['summary']['total_calls'] == len(benchmark.PIPELINE_QUERIES) * benchmark.PERF_RUNS
    assert answer not in report


def test_pipeline_failure_is_explicit_without_retaining_exception_text(benchmark, monkeypatch):
    from jarvis.reply import engine
    failure = RuntimeError('owned private failure detail')
    def run(*args, **kwargs):
        raise failure
    monkeypatch.setattr(engine, 'run_reply_engine', run)
    with pytest.raises(RuntimeError) as raised:
        benchmark.test_pipeline_timings_by_context()
    assert raised.value is failure
    report = next(benchmark.PERF_REPORT_DIR.glob('pipeline-*.json')).read_text()
    payload = json.loads(report)
    assert payload['status'] == 'failed'
    assert payload['failure_type'] == type(failure).__name__
    assert str(failure) not in report


@pytest.mark.parametrize('request_fails', [True, False])
def test_report_failure_does_not_hide_original_error(benchmark, monkeypatch, tmp_path, capsys, request_fails):
    target = tmp_path / 'owned-file'
    target.write_text('owned marker')
    monkeypatch.setattr(benchmark, 'PERF_REPORT_DIR', target)
    failure = RuntimeError('owned private backend detail')
    def direct(*args, **kwargs):
        if request_fails:
            raise failure
        return 'OK'
    monkeypatch.setattr(OllamaBackend, 'direct', direct)
    with pytest.raises(RuntimeError if request_fails else FileExistsError) as raised:
        benchmark.test_micro_benchmark_tiny_prompt()
    if request_fails:
        assert raised.value is failure
        output = capsys.readouterr().out
        assert 'FileExistsError' in output and 'report' in output
        assert str(failure) not in output
        assert str(target) not in output
    assert target.read_text() == 'owned marker'


@pytest.fixture
def spoken_voice(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from jarvis.output.tts import PiperTTS

    voice = tmp_path / 'private-fixture-directory' / 'test-voice.onnx'
    voice.parent.mkdir()
    voice.touch()
    voice.with_suffix('.onnx.json').write_text(json.dumps({
        'phoneme_type': 'espeak', 'espeak': {'voice': 'en-gb'},
    }))
    frames = np.ones(50, dtype=np.int16)

    def initialise(speech):
        speech._sample_rate = 100
        speech._voice = SimpleNamespace(synthesize=lambda *args: [
            SimpleNamespace(audio_int16_array=frames),
        ])
        return True

    monkeypatch.setattr(PiperTTS, '_ensure_initialized', initialise)
    return voice, frames


@pytest.fixture
def spoken_sample(benchmark, spoken_voice, monkeypatch):
    from jarvis.reply import engine
    from jarvis.tools import registry

    voice, frames = spoken_voice
    answer = 'private benchmark fixture answer'

    def respond(db, cfg, tts, query, dialogue, *, language, quiet, spoken_output):
        assert spoken_output and quiet
        assert language == 'en'
        visible = {'stop', 'toolSearchTool'}
        assert (cfg.location_enabled, set(engine.available_builtin_tools(cfg)),
                set(registry.available_builtin_tools(cfg))) == (False, visible, visible)
        assert cfg.llm_provider == 'ollama'
        assert cfg.llm_base_url == benchmark.OLLAMA_URL
        assert cfg.llm_chat_model == benchmark.PERF_MODEL
        return OllamaBackend(benchmark.OLLAMA_URL).direct(benchmark.PERF_MODEL, 'system', query)

    monkeypatch.setattr(engine, 'run_reply_engine', respond)
    monkeypatch.setattr(OllamaBackend, 'direct', lambda *args, **kwargs: answer)
    monkeypatch.setenv('EVAL_JUDGE_BASE_URL', 'http://unexpected.invalid')
    monkeypatch.setenv('EVAL_JUDGE_PROVIDER', 'openai_compatible')
    monkeypatch.setenv('EVAL_JUDGE_MODEL', 'unexpected-model')
    return voice, answer, frames


def test_spoken_benchmark_reports_time_to_a_non_silent_buffer(benchmark, spoken_sample, monkeypatch, tmp_path):
    from pathlib import Path

    voice, answer, _frames = spoken_sample
    user_home = tmp_path / 'outside-benchmark-home'
    user_home.mkdir()
    monkeypatch.setenv('HOME', str(user_home))
    monkeypatch.setenv('USERPROFILE', str(user_home))
    load = builtins.__import__
    seen_runtime_imports = []

    def require_owned_home(name, *args, **kwargs):
        if name in {'jarvis.reply', 'jarvis.output', 'jarvis.tools'}:
            seen_runtime_imports.append(name)
            assert Path.home().is_dir() and Path.home().parent == tmp_path
            assert Path.home() != user_home
        return load(name, *args, **kwargs)

    with monkeypatch.context() as runtime:
        runtime.setattr(builtins, '__import__', require_owned_home)
        benchmark.test_spoken_pipeline_timings(voice, monkeypatch, tmp_path)
    assert seen_runtime_imports

    report = next(benchmark.PERF_REPORT_DIR.glob('spoken-*.json')).read_text()
    payload = json.loads(report)
    assert payload['status'] == 'completed'
    speech = payload['first_audio']
    assert speech['voice'] == voice.stem
    assert speech['mean_sec'] > 0
    assert speech['p50_sec'] > 0
    assert speech['p95_sec'] > 0
    assert all(sample['outcome'] == 'completed' and sample['first_audio_sec'] > 0
               for sample in speech['samples'])
    assert answer not in report
    assert str(voice.parent) not in report


@pytest.mark.skipif(sys.platform == 'win32', reason="Windows cannot create a literal ':memory:' filename")
def test_spoken_benchmark_ignores_a_graph_in_the_callers_directory(
    benchmark, spoken_voice, monkeypatch, tmp_path,
):
    from contextlib import closing

    from jarvis.memory.graph import GraphMemoryStore
    from jarvis.reply import engine

    voice, _frames = spoken_voice
    caller = tmp_path / 'caller'
    caller.mkdir()
    marker = 'Fixture profile marker 7130'
    with closing(GraphMemoryStore(str(caller / ':memory:'))) as graph:
        graph.create_node('Fixture profile', 'Synthetic graph data', data=marker, parent_id='user')
    monkeypatch.chdir(caller)
    monkeypatch.setattr(engine, 'plan_query', lambda **kwargs: ['Reply to the user.'])
    monkeypatch.setattr(engine, 'select_tools', lambda **kwargs: [])
    monkeypatch.setattr(OllamaBackend, 'direct', lambda *args, **kwargs: 'Hello there.')
    prompts = []

    def chat(_backend, _model, messages, **kwargs):
        prompts.append(messages)
        return {'message': {'content': 'Hello there.'}}

    monkeypatch.setattr(OllamaBackend, 'chat', chat)
    benchmark.test_spoken_pipeline_timings(voice, monkeypatch, tmp_path)

    assert prompts
    assert all(marker not in message['content'] for prompt in prompts for message in prompt)


def test_spoken_benchmark_uses_shipped_stage_timeouts(benchmark, spoken_sample, monkeypatch, tmp_path):
    from jarvis.config import get_default_config
    from jarvis.reply import engine

    settings = get_default_config()
    stages = ('llm_tools_timeout_sec', 'planner_timeout_sec', 'llm_chat_timeout_sec')
    voice, _answer, _frames = spoken_sample
    respond = engine.run_reply_engine
    observed = []

    def record_timeouts(db, cfg, tts, query, dialogue, **options):
        observed.append(tuple(getattr(cfg, stage, None) for stage in stages))
        return respond(db, cfg, tts, query, dialogue, **options)

    monkeypatch.setattr(engine, 'run_reply_engine', record_timeouts)
    benchmark.test_spoken_pipeline_timings(voice, monkeypatch, tmp_path)

    assert observed
    assert set(observed) == {tuple(settings[stage] for stage in stages)}


def test_silent_playback_fails_without_recording_a_latency(benchmark, spoken_sample, monkeypatch, tmp_path):
    voice, _answer, frames = spoken_sample
    frames.fill(0)
    with pytest.raises(AssertionError, match='no audible samples'):
        benchmark.test_spoken_pipeline_timings(voice, monkeypatch, tmp_path)

    payload = json.loads(next(benchmark.PERF_REPORT_DIR.glob('spoken-*.json')).read_text())
    assert payload['status'] == 'failed'
    speech = payload['first_audio']
    assert speech['p50_sec'] is None
    assert speech['samples'] == [{'outcome': 'silent', 'first_audio_sec': None}]


def test_empty_spoken_reply_is_retained_as_a_failed_sample(benchmark, spoken_sample, monkeypatch, tmp_path):
    voice, _answer, _frames = spoken_sample
    monkeypatch.setattr(OllamaBackend, 'direct', lambda *args, **kwargs: '')
    with pytest.raises(AssertionError, match='empty spoken reply'):
        benchmark.test_spoken_pipeline_timings(voice, monkeypatch, tmp_path)

    payload = json.loads(next(benchmark.PERF_REPORT_DIR.glob('spoken-*.json')).read_text())
    assert payload['status'] == 'failed'
    assert payload['first_audio']['samples'] == [{'outcome': 'empty_reply', 'first_audio_sec': None}]


def test_spoken_benchmark_rejects_a_voice_that_needs_auxiliary_downloads(
    benchmark, spoken_sample, monkeypatch, tmp_path,
):
    from jarvis.output.tts import PiperTTS

    voice, _answer, _frames = spoken_sample
    voice.with_suffix('.onnx.json').write_text(json.dumps({
        'phoneme_type': 'pinyin', 'espeak': {'voice': 'en-gb'},
    }))

    def unexpected_start(*args, **kwargs):
        pytest.fail('An unsupported phonemiser must not reach Piper')

    monkeypatch.setattr(PiperTTS, 'start', unexpected_start)
    with pytest.raises(ValueError, match='English eSpeak'):
        benchmark.test_spoken_pipeline_timings(voice, monkeypatch, tmp_path)


def test_spoken_timing_includes_the_reply_and_stops_at_the_first_non_silent_buffer(
    benchmark, spoken_sample, monkeypatch, tmp_path,
):
    from jarvis.reply import engine

    voice, _answer, frames = spoken_sample
    frames.resize(4096, refcheck=False)
    frames.fill(0)
    frames[2048:3072] = 1
    clock = 100.0
    deliveries = []
    respond = engine.run_reply_engine
    observe = benchmark._SpokenTimings.observe_audio

    def reply(*args, **kwargs):
        nonlocal clock
        deliveries.append((clock, []))
        clock += 2.0
        return respond(*args, **kwargs)

    def deliver(timings, buffer):
        nonlocal clock
        clock += 0.5
        deliveries[-1][1].append((clock, bool(buffer.any())))
        observe(timings, buffer)

    monkeypatch.setattr(benchmark, 'perf_counter', lambda: clock)
    monkeypatch.setattr(engine, 'run_reply_engine', reply)
    monkeypatch.setattr(benchmark._SpokenTimings, 'observe_audio', deliver)
    benchmark.test_spoken_pipeline_timings(voice, monkeypatch, tmp_path)

    payload = json.loads(next(benchmark.PERF_REPORT_DIR.glob('spoken-*.json')).read_text())
    samples = payload['first_audio']['samples']
    for sample, (accepted, buffers) in zip(samples, deliveries, strict=True):
        first_audible = next(at for at, audible in buffers if audible)
        assert accepted < buffers[0][0] < first_audible < buffers[-1][0]
        assert sample['first_audio_sec'] == first_audible - accepted
