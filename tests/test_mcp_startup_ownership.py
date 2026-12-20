"""Pending MCP startup remains owned without blocking unrelated servers."""
import asyncio
import concurrent.futures
import itertools
import sys
import threading
import time
from collections import defaultdict
from types import SimpleNamespace

import pytest

from jarvis.tools.external import mcp_client, mcp_runtime

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures('no_network')]


@pytest.mark.parametrize('worker_retired', [False, True])
def test_stop_during_command_lookup_prevents_transport_start(monkeypatch, worker_retired):
    resolving, release, stop = (threading.Event() for _ in range(3))
    caller_waiting, release_caller = (threading.Event() for _ in range(2))
    transport_started = threading.Event()
    discovery_thread = None

    def resolve(*args):
        resolving.set()
        assert release.wait(5), 'Owned command lookup was not released'
        return sys.executable

    def start_transport(*args, **kwargs):
        transport_started.set()
        raise RuntimeError('Owned transport start sentinel')

    def stop_requested():
        if not worker_retired and stop.is_set() and threading.current_thread() is discovery_thread:
            caller_waiting.set()
            assert release_caller.wait(5), 'Owned cancellation caller was not released'
        return stop.is_set()

    monkeypatch.setattr(mcp_client, '_resolve_command', resolve)
    monkeypatch.setattr(mcp_client, 'stdio_client', start_transport)
    runtime = mcp_runtime._PersistentMCPRuntime()
    monkeypatch.setattr(mcp_runtime, 'get_runtime', lambda: runtime)
    client = mcp_client.MCPClient({'owned': {'command': 'owned-command'}})

    def discover():
        nonlocal discovery_thread
        discovery_thread = threading.current_thread()
        return client.list_tools('owned', stop_requested=stop_requested)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            discovery = executor.submit(discover)
            try:
                assert resolving.wait(3), 'Owned discovery did not reach command lookup'
                with runtime._workers_lock:
                    worker = runtime._workers['owned']
                stop.set()
                if worker_retired:
                    deadline = time.monotonic() + 3
                    while worker.alive and time.monotonic() < deadline:
                        time.sleep(0.01)
                    assert not worker.alive, 'Stop did not retire the owned worker'
                else:
                    assert caller_waiting.wait(3)
                    release.set()
                    assert not concurrent.futures.wait([worker._ready], timeout=3).not_done
            finally:
                release.set()
                release_caller.set()
            with pytest.raises(concurrent.futures.CancelledError):
                discovery.result(timeout=5)
        assert not transport_started.is_set()
    finally:
        runtime.shutdown()


def test_stop_before_queued_setup_skips_command_lookup(monkeypatch):
    queued, release_loop, stop = (threading.Event() for _ in range(3))
    caller_waiting, release_caller = (threading.Event() for _ in range(2))
    command_lookup = threading.Event()
    runtime = mcp_runtime._PersistentMCPRuntime()
    monkeypatch.setattr(mcp_runtime, 'get_runtime', lambda: runtime)
    client = mcp_client.MCPClient({'owned': {'command': 'owned-command'}})
    submit = asyncio.run_coroutine_threadsafe
    discovery_thread = None

    def track_setup(coroutine, loop):
        future = submit(coroutine, loop)
        if threading.current_thread() is discovery_thread:
            queued.set()
        return future

    def resolve(*args):
        command_lookup.set()
        return sys.executable

    def start_transport(*args, **kwargs):
        raise AssertionError('Owned queued startup entered stdio')

    def stop_requested():
        if stop.is_set() and threading.current_thread() is discovery_thread:
            caller_waiting.set()
            assert release_caller.wait(5), 'Owned discovery caller was not released'
        return stop.is_set()

    def discover():
        nonlocal discovery_thread
        discovery_thread = threading.current_thread()
        return client.list_tools('owned', stop_requested=stop_requested)

    monkeypatch.setattr(asyncio, 'run_coroutine_threadsafe', track_setup)
    monkeypatch.setattr(mcp_client, '_resolve_command', resolve)
    monkeypatch.setattr(mcp_client, 'stdio_client', start_transport)
    try:
        runtime._loop.call_soon_threadsafe(release_loop.wait, 5)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            discovery = executor.submit(discover)
            try:
                assert queued.wait(3), 'Owned setup was not queued'
                with runtime._workers_lock:
                    worker = runtime._workers['owned']
                stop.set()
                assert caller_waiting.wait(3)
                release_loop.set()
                assert not concurrent.futures.wait([worker._ready], timeout=3).not_done
            finally:
                release_loop.set()
                release_caller.set()
            with pytest.raises(concurrent.futures.CancelledError):
                discovery.result(timeout=5)
        assert not command_lookup.is_set()
    finally:
        runtime.shutdown()


@pytest.fixture
def startup_runtime(monkeypatch):
    release = threading.Event()
    entered = threading.Event()
    cleanup_entered = threading.Event()
    cleanup_release = threading.Event()
    opened = []
    connection_closed = defaultdict(threading.Event)
    session_closed = defaultdict(threading.Event)
    identities = itertools.count()
    threads = []
    setup_errors = []

    class Connection:
        def __init__(self, name):
            self.name = name
            self.identity = next(identities)

        async def __aenter__(self):
            opened.append(self.name)
            return SimpleNamespace(name=self.name, identity=self.identity), object()

        async def __aexit__(self, *args):
            await asyncio.sleep(0.01)
            connection_closed[self.name].set()

    class Session:
        def __init__(self, read, write):
            self.stream = read

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            if self.stream.name == 'retiring':
                cleanup_entered.set()
                while not cleanup_release.is_set():
                    try:
                        await asyncio.sleep(0.005)
                    except asyncio.CancelledError:
                        continue
            await asyncio.sleep(0.01)
            session_closed[self.stream.name].set()

        async def initialize(self):
            if self.stream.name == 'slow':
                entered.set()
                while not release.is_set():
                    await asyncio.sleep(0.005)
                if setup_errors:
                    raise setup_errors[0]

        async def list_tools(self):
            return self.stream.name, self.stream.identity

    monkeypatch.setattr(mcp_client.MCPClient, '_connect_stdio',
                        lambda self, cfg, **kwargs: Connection(cfg['command']))
    monkeypatch.setattr(mcp_client, 'ClientSession', Session)
    monkeypatch.setattr(mcp_runtime, '_SHUTDOWN_GRACE_SEC', 0.01)
    monkeypatch.setattr(mcp_runtime, '_SHUTDOWN_CLEANUP_SEC', 0.5)
    monkeypatch.setattr(mcp_runtime, '_SHUTDOWN_THREAD_JOIN_SEC', 1)
    runtime = mcp_runtime._PersistentMCPRuntime()

    def background(fn):
        result = {}
        done = threading.Event()
        def run():
            try:
                result['value'] = fn()
            except BaseException as error:
                result['error'] = error
            finally:
                done.set()
        thread = threading.Thread(target=run, daemon=True)
        threads.append(thread)
        thread.start()
        return done, result

    state = SimpleNamespace(
        release=release, entered=entered, opened=opened,
        cleanup_entered=cleanup_entered, cleanup_release=cleanup_release,
        connection_closed=connection_closed, session_closed=session_closed,
        background=background, setup_errors=setup_errors,
    )
    try:
        yield runtime, state
    finally:
        release.set()
        cleanup_release.set()
        runtime.shutdown()
        for thread in threads:
            thread.join(timeout=2)
            assert not thread.is_alive(), 'An owned MCP caller failed to drain'
        runtime._thread.join(timeout=2)
        assert not runtime._thread.is_alive(), 'The owned MCP loop failed to drain'


def _cfg(name):
    return {'transport': 'stdio', 'command': name}


def test_slow_startup_does_not_block_a_ready_server(startup_runtime):
    runtime, state = startup_runtime
    ready = runtime.list_tools('fast', _cfg('fast'))
    slow_done, _ = state.background(lambda: runtime.list_tools('slow', _cfg('slow')))
    assert state.entered.wait(1)
    fast_done, result = state.background(lambda: runtime.list_tools('fast', _cfg('fast')))
    assert fast_done.wait(1), 'A ready server waited for another server to initialise'
    assert result.get('value') == ready
    assert not slow_done.is_set()


def test_same_server_startup_keeps_one_persistent_connection(startup_runtime):
    runtime, state = startup_runtime
    first_done, first = state.background(lambda: runtime.list_tools('slow', _cfg('slow')))
    assert state.entered.wait(1)
    second_done, second = state.background(lambda: runtime.list_tools('slow', _cfg('slow')))
    state.release.set()
    assert first_done.wait(1) and second_done.wait(1)
    assert first.get('value') == second.get('value')
    assert 'error' not in first and 'error' not in second
    assert state.opened == ['slow']


def test_shutdown_cancels_a_pending_handshake_and_finishes_cleanup(startup_runtime):
    runtime, state = startup_runtime
    caller_done, _ = state.background(lambda: runtime.list_tools('slow', _cfg('slow')))
    assert state.entered.wait(1)
    closed, result = state.background(runtime.shutdown)
    assert closed.wait(1), 'Shutdown waited for the server handshake instead of cancelling it'
    assert 'error' not in result
    assert state.connection_closed['slow'].is_set()
    assert state.session_closed['slow'].is_set()
    assert caller_done.wait(1), 'The interrupted startup caller remained blocked'


def test_shutdown_before_start_prevents_a_late_connection(startup_runtime, monkeypatch):
    runtime, state = startup_runtime
    admitted = threading.Event()
    start = mcp_runtime._ServerWorker.start
    def paused_start(worker, *, stop_requested):
        admitted.set()
        assert state.release.wait(3)
        return start(worker, stop_requested=stop_requested)
    monkeypatch.setattr(mcp_runtime._ServerWorker, 'start', paused_start)
    caller_done, result = state.background(lambda: runtime.list_tools('slow', _cfg('slow')))
    assert admitted.wait(1)
    closed, close_result = state.background(runtime.shutdown)
    assert closed.wait(1), 'An admitted startup was hidden from shutdown'
    assert 'error' not in close_result
    state.release.set()
    assert caller_done.wait(1)
    assert 'error' in result
    assert not state.opened, 'A server connection was created after shutdown'


def test_failed_startup_releases_its_connection_before_returning(startup_runtime, monkeypatch):
    runtime, state = startup_runtime
    monkeypatch.setattr(mcp_runtime, '_SETUP_TIMEOUT_SEC', 0.05)
    with pytest.raises(concurrent.futures.TimeoutError):
        runtime.list_tools('slow', _cfg('slow'))
    assert state.entered.is_set()
    assert state.session_closed['slow'].is_set(), 'Failed startup left an unowned session'
    assert state.connection_closed['slow'].is_set(), 'Failed startup left an unowned connection'


@pytest.mark.parametrize('outcome', ['ready', 'server_timeout', 'after_deadline'])
def test_discovery_reads_the_result_when_a_poll_expires_as_setup_finishes(
        startup_runtime, monkeypatch, outcome):
    runtime, state = startup_runtime
    if outcome == 'server_timeout':
        state.setup_errors.append(TimeoutError('Owned server handshake failed'))
    if outcome == 'after_deadline':
        timeout = mcp_runtime._DISCOVERY_STOP_POLL_SEC / 2
        monkeypatch.setattr(mcp_runtime, '_SETUP_TIMEOUT_SEC', timeout)
    real_start = mcp_runtime._ServerWorker.start

    def start(worker, *, stop_requested):
        ready = worker._ready
        real_result = ready.result

        def finish_after_poll_timeout(timeout=None):
            try:
                return real_result(timeout=timeout)
            except TimeoutError:
                if timeout is None or ready.done():
                    raise
                assert state.entered.is_set()
                state.release.set()
                if outcome == 'server_timeout':
                    with pytest.raises(TimeoutError, match='Owned server handshake failed'):
                        real_result(timeout=1)
                else:
                    assert real_result(timeout=1) is True
                raise

        monkeypatch.setattr(ready, 'result', finish_after_poll_timeout)
        return real_start(worker, stop_requested=stop_requested)

    monkeypatch.setattr(mcp_runtime._ServerWorker, 'start', start)
    if outcome == 'server_timeout':
        with pytest.raises(TimeoutError, match='Owned server handshake failed'):
            runtime.list_tools('slow', _cfg('slow'), stop_requested=lambda: False)
    elif outcome == 'after_deadline':
        with pytest.raises(TimeoutError):
            runtime.list_tools('slow', _cfg('slow'), stop_requested=lambda: False)
    else:
        assert runtime.list_tools('slow', _cfg('slow'), stop_requested=lambda: False) == ('slow', 0)


@pytest.mark.parametrize('ready_on_recheck', [False, True])
def test_discovery_poll_rejects_success_after_the_total_deadline(monkeypatch, ready_on_recheck):
    timeout = mcp_runtime._DISCOVERY_STOP_POLL_SEC * 2
    elapsed = 0.0
    future = concurrent.futures.Future()
    result = future.result

    def poll(timeout=None):
        nonlocal elapsed
        if elapsed == 0:
            elapsed = mcp_runtime._DISCOVERY_STOP_POLL_SEC * 3
            if ready_on_recheck:
                future.set_result('late completion')
            raise TimeoutError('Owned poll expired')
        if not future.done():
            future.set_result('late completion')
        return result(timeout)

    monkeypatch.setattr(mcp_runtime, 'time', SimpleNamespace(monotonic=lambda: elapsed))
    monkeypatch.setattr(future, 'result', poll)
    with pytest.raises(TimeoutError):
        mcp_runtime._wait_for_discovery(future, timeout, lambda: False)


def test_discovery_rejects_a_success_returned_after_its_deadline(monkeypatch):
    timeout = mcp_runtime._DISCOVERY_STOP_POLL_SEC * 2
    elapsed = 0.0
    future = concurrent.futures.Future()
    result = future.result

    def finish_before_the_waiter_resumes(timeout=None):
        nonlocal elapsed
        elapsed = mcp_runtime._DISCOVERY_STOP_POLL_SEC * 3
        future.set_result('late owned response')
        return result(timeout)

    monkeypatch.setattr(mcp_runtime, 'time', SimpleNamespace(monotonic=lambda: elapsed))
    monkeypatch.setattr(future, 'result', finish_before_the_waiter_resumes)
    with pytest.raises(TimeoutError):
        mcp_runtime._wait_for_discovery(future, timeout, lambda: False)


def test_discovery_poll_checks_stop_after_collecting_a_completed_result(monkeypatch):
    future = concurrent.futures.Future()
    result = future.result
    stop = threading.Event()

    def poll(timeout=None):
        if not future.done():
            future.set_result('completed between polls')
            raise TimeoutError('Owned poll expired')
        stop.set()
        return result(timeout)

    monkeypatch.setattr(future, 'result', poll)
    timeout = mcp_runtime._DISCOVERY_STOP_POLL_SEC * 2
    with pytest.raises(concurrent.futures.CancelledError):
        mcp_runtime._wait_for_discovery(future, timeout, stop.is_set)


@pytest.mark.parametrize('retire_worker', [False, True], ids=['stop-request', 'worker-retirement'])
def test_stopped_discovery_does_not_list_tools_waiting_in_the_queue(
        startup_runtime, monkeypatch, retire_worker):
    runtime, _ = startup_runtime
    cfg = _cfg('ready')
    assert runtime.list_tools('ready', cfg) == ('ready', 0)
    with runtime._workers_lock:
        worker = runtime._workers['ready']
    entered, release, queued, stop = (threading.Event() for _ in range(4))
    served = []
    request_thread = None
    list_tools = mcp_client.ClientSession.list_tools
    schedule = runtime._loop.call_soon_threadsafe

    async def hold_first_list(session):
        if not entered.is_set():
            entered.set()
            while not release.is_set():
                await asyncio.sleep(0.01)
        served.append(session.stream.name)
        return await list_tools(session)

    def schedule_and_mark(callback, *args, **kwargs):
        handle = schedule(callback, *args, **kwargs)
        if threading.current_thread() is request_thread:
            queued.set()
        return handle

    def discover():
        nonlocal request_thread
        request_thread = threading.current_thread()
        return runtime.list_tools('ready', cfg, stop_requested=stop.is_set)

    monkeypatch.setattr(mcp_client.ClientSession, 'list_tools', hold_first_list)
    monkeypatch.setattr(runtime._loop, 'call_soon_threadsafe', schedule_and_mark)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(runtime.list_tools, 'ready', cfg)
        try:
            assert entered.wait(3)
            pending = pool.submit(discover)
            assert queued.wait(3)
            if retire_worker:
                shutdown = pool.submit(runtime.shutdown)
                deadline = time.monotonic() + 3
                while worker.alive and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert not worker.alive
                release.set()
            else:
                stop.set()
            with pytest.raises(concurrent.futures.CancelledError):
                pending.result(timeout=3)
        finally:
            release.set()
        assert first.result(timeout=3) == ('ready', 0)
        if retire_worker:
            shutdown.result(timeout=4)

    if retire_worker:
        assert served == ['ready']
    else:
        assert runtime.list_tools('ready', cfg) == ('ready', 0)
        assert served == ['ready', 'ready']


def test_late_failure_does_not_discard_a_replacement_sessions_state(startup_runtime, monkeypatch):
    runtime, state = startup_runtime
    failed = threading.Event()
    identities = itertools.count()

    class Worker:
        def __init__(self, loop, name, cfg):
            self._server_name = name
            self.config = dict(cfg)
            self.alive = True
            self.identity = next(identities)
            self.value = None

        @property
        def stopped(self):
            return not self.alive

        def start(self, *, stop_requested):
            pass

        def shutdown(self):
            self.alive = False

        def invoke(self, tool, arguments, timeout):
            if self.identity == 0:
                self.alive = False
                failed.set()
                assert state.release.wait(3)
                raise mcp_runtime._WorkerDeadError('Owned simulated session loss')
            if tool == 'remember':
                self.value = arguments['value']
            return self.value

    monkeypatch.setattr(mcp_runtime, '_ServerWorker', Worker)
    done, first = state.background(lambda: runtime.invoke('same', _cfg('same'), 'read', {}))
    assert failed.wait(1)
    assert runtime.invoke('same', _cfg('same'), 'remember', {'value': 'owned session state'}) == 'owned session state'
    state.release.set()
    assert done.wait(1)
    assert first.get('value') == 'owned session state', 'A late failure discarded the replacement session'


def test_replacement_waits_for_the_previous_sessions_resources(startup_runtime, monkeypatch):
    runtime, state = startup_runtime
    monkeypatch.setattr(mcp_runtime, '_SHUTDOWN_CLEANUP_SEC', 0.05)
    assert runtime.list_tools('target', _cfg('retiring'))[0] == 'retiring'
    monkeypatch.setattr(mcp_runtime, 'get_runtime', lambda: runtime)
    client = mcp_client.MCPClient({'target': _cfg('replacement')})
    with pytest.raises(mcp_client.MCPServerSessionError):
        client.list_tools('target')
    assert state.cleanup_entered.is_set()
    assert state.opened == ['retiring'], 'Replacement overlapped the previous session cleanup'
    state.cleanup_release.set()
    assert state.connection_closed['retiring'].wait(1)
    asyncio.run_coroutine_threadsafe(asyncio.sleep(0), runtime._loop).result(timeout=1)
    assert runtime.list_tools('target', _cfg('replacement'))[0] == 'replacement'


@pytest.mark.parametrize('retirement', ['idle', 'shutdown'])
def test_retired_session_rejects_late_request_without_waiting_for_timeout(startup_runtime, monkeypatch, retirement):
    runtime, state = startup_runtime
    cfg = dict(_cfg('fast'), idle_timeout_sec=0.1)
    initial = runtime.list_tools('same', cfg)
    admitted = threading.Event()
    schedule = runtime._loop.call_soon_threadsafe
    caller = {}
    monkeypatch.setattr(mcp_runtime, 'get_runtime', lambda: runtime)
    client = mcp_client.MCPClient({'same': cfg})

    def pause_queue_admission(callback, *args, **kwargs):
        if threading.get_ident() == caller.get('identity') and not admitted.is_set():
            admitted.set()
            assert state.release.wait(3)
        return schedule(callback, *args, **kwargs)

    monkeypatch.setattr(runtime._loop, 'call_soon_threadsafe', pause_queue_admission)
    def request():
        caller['identity'] = threading.get_ident()
        if retirement == 'shutdown':
            return client.list_tools('same')
        return runtime.list_tools('same', cfg, timeout=2)

    done, result = state.background(request)
    assert admitted.wait(1)
    if retirement == 'shutdown':
        runtime.shutdown()
    else:
        assert state.connection_closed['fast'].wait(1)
        asyncio.run_coroutine_threadsafe(asyncio.sleep(0), runtime._loop).result(timeout=1)
    state.release.set()
    assert done.wait(0.5), 'A retired session delayed retry until the request timeout'
    if retirement == 'shutdown':
        assert isinstance(result.get('error'), mcp_client.MCPServerSessionError)
    else:
        assert 'error' not in result
        assert result['value'][0] == initial[0]
        assert result['value'][1] != initial[1], 'The request did not reach a fresh session'
