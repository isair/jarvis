"""Persistent MCP runtime.

Each configured MCP server runs as a subprocess that we talk to over
stdio. The naive "open session, call tool, close session" pattern works
for stateless servers but breaks any server that owns external state,
because closing the session terminates the subprocess and any child
processes it spawned. The motivating case is ``chrome-devtools-mcp``:
its server launches Chrome on first navigation; tearing down the
session kills Chrome the moment the tool returns.

This module keeps one stdio session per server alive across tool
invocations. A single background thread runs an asyncio event loop;
each server has a long-lived task that holds the session open and pulls
``call_tool`` requests off a queue.

Per-server serialisation
------------------------
Tool calls to a single server run sequentially: the worker awaits
``queue.get()`` then ``session.call_tool(...)`` before pulling the next
request. This is intentional — stdio MCP is single-channel per session,
and stateful servers (e.g. browser automation) cannot meaningfully
parallelise calls anyway. Calls to different servers run in parallel
because each server has its own worker task.

Optional idle reaping
---------------------
A server config may set ``idle_timeout_sec`` to have its worker
self-terminate after that long without activity. Stateful servers
(chrome-devtools-mcp) should leave it unset so the underlying
process (Chrome) stays resident. Stateless servers (e.g. transcript
fetchers) can opt in to free their subprocess between bursts of use.

Optional invoke timeout
------------------------
A server config may set ``timeout_sec`` to bound how long a single
``call_tool`` or ``list_tools`` round trip waits, overriding
``_DEFAULT_INVOKE_TIMEOUT_SEC``. Servers whose tools legitimately run
long (e.g. delegating a task to an external CLI agent) should raise
this; a bare ``concurrent.futures.TimeoutError`` propagates on expiry.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import math
import threading
import time
from typing import Any, Callable, Dict, Optional

from ...debug import debug_log
from . import mcp_client as _mcp_client_module
from .mcp_client import MCPClient

_DEFAULT_INVOKE_TIMEOUT_SEC = 120.0
_SETUP_TIMEOUT_SEC = 30.0
_SHUTDOWN_THREAD_JOIN_SEC = 5.0
_SHUTDOWN_GRACE_SEC = 0.25
_SHUTDOWN_CLEANUP_SEC = 2.0
_DISCOVERY_STOP_POLL_SEC = 0.1


def _wait_for_discovery(
    future: concurrent.futures.Future[Any], timeout: float,
    stop_requested: Callable[[], bool] | None,
) -> Any:
    """Wait for a discovery stage while retaining its original timeout."""
    if stop_requested is None:
        return future.result(timeout=timeout)
    deadline = time.monotonic() + timeout
    while not stop_requested():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise concurrent.futures.TimeoutError
        interval = min(remaining, _DISCOVERY_STOP_POLL_SEC)
        try:
            result = future.result(timeout=interval)
        except concurrent.futures.TimeoutError:
            if stop_requested():
                break
            if remaining <= _DISCOVERY_STOP_POLL_SEC:
                raise
            # The future can finish between an expired poll and this check.
            if not future.done():
                continue
            if time.monotonic() >= deadline:
                raise
            result = future.result()
        if stop_requested():
            break
        if time.monotonic() >= deadline:
            raise concurrent.futures.TimeoutError
        return result
    raise concurrent.futures.CancelledError


def _resolve_invoke_timeout(server_cfg: Dict[str, Any]) -> float:
    """Return the invoke timeout for ``server_cfg``: its ``timeout_sec``
    override if set, finite, and positive, otherwise
    ``_DEFAULT_INVOKE_TIMEOUT_SEC``. Non-finite or non-positive values are
    rejected rather than passed to ``Future.result(timeout=...)``, whose
    wait semantics are undefined for ``nan`` and meaningless for <= 0."""
    raw = server_cfg.get("timeout_sec")
    if raw is None:
        return _DEFAULT_INVOKE_TIMEOUT_SEC
    if isinstance(raw, bool):
        debug_log(
            f"mcp server timeout_sec is a boolean ({raw}); "
            "falling back to default "
            f"({_DEFAULT_INVOKE_TIMEOUT_SEC}s)",
            "mcp",
        )
        return _DEFAULT_INVOKE_TIMEOUT_SEC
    try:
        value = float(raw)
    except (TypeError, ValueError):
        debug_log(
            f"mcp server timeout_sec={raw!r} could not be converted to float; "
            f"falling back to default ({_DEFAULT_INVOKE_TIMEOUT_SEC}s)",
            "mcp",
        )
        return _DEFAULT_INVOKE_TIMEOUT_SEC
    if not math.isfinite(value) or value <= 0:
        debug_log(
            f"mcp server timeout_sec={value} is non-finite or non-positive; "
            f"falling back to default ({_DEFAULT_INVOKE_TIMEOUT_SEC}s)",
            "mcp",
        )
        return _DEFAULT_INVOKE_TIMEOUT_SEC
    return value


_runtime_lock = threading.Lock()
_runtime: Optional["_PersistentMCPRuntime"] = None


def get_runtime() -> "_PersistentMCPRuntime":
    """Return the shared persistent runtime, starting it on first use."""
    global _runtime
    with _runtime_lock:
        if _runtime is None or _runtime.closed:
            _runtime = _PersistentMCPRuntime()
        return _runtime


def shutdown_runtime() -> None:
    """Tear down the shared runtime. Safe to call multiple times."""
    global _runtime
    with _runtime_lock:
        instance = _runtime
        _runtime = None
    if instance is not None:
        try:
            instance.shutdown()
        except Exception as e:  # noqa: BLE001
            debug_log(f"persistent MCP runtime shutdown error: {e}", "mcp")


class _PersistentMCPRuntime:
    """Owns the background event loop and the per-server worker tasks."""

    def __init__(self) -> None:
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._workers: Dict[str, "_ServerWorker"] = {}
        self._workers_lock = threading.Lock()
        self._server_locks = {}
        self._shutdown_lock = threading.Lock()
        self.closed = False
        self._start_loop()

    def _start_loop(self) -> None:
        loop_ready = threading.Event()

        def _runner() -> None:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            loop_ready.set()
            try:
                self._loop.run_forever()
            finally:
                try:
                    # Give cancellation a running loop in which to release resources.
                    pending = asyncio.all_tasks(self._loop)
                    for task in pending:
                        if not task.cancelling():
                            task.cancel()
                    if pending:
                        _, remaining = self._loop.run_until_complete(
                            asyncio.wait(pending, timeout=_SHUTDOWN_CLEANUP_SEC)
                        )
                        if remaining:
                            debug_log('MCP runtime cleanup exceeded its deadline', 'mcp')
                except Exception as e:  # noqa: BLE001
                    debug_log(f"MCP runtime task cleanup error: {e}", "mcp")
                try:
                    self._loop.close()
                except Exception as e:  # noqa: BLE001
                    debug_log(f"MCP runtime loop close error: {e}", "mcp")

        self._thread = threading.Thread(
            target=_runner, daemon=True, name="JarvisMCPRuntime"
        )
        self._thread.start()
        if not loop_ready.wait(timeout=5):
            raise RuntimeError("Persistent MCP runtime event loop failed to start")

    def invoke(
        self,
        server_name: str,
        server_cfg: Dict[str, Any],
        tool_name: str,
        arguments: Optional[Dict[str, Any]],
        timeout: Optional[float] = None,
    ) -> Any:
        """Call a tool on the named server, retrying once if the worker died.

        ``timeout`` bounds the call_tool round trip (not setup). On expiry,
        a ``concurrent.futures.TimeoutError`` is raised. If the worker
        died during the call (e.g. the subprocess crashed), the timeout
        is converted to ``_WorkerDeadError`` so this method's retry path
        can replace the worker transparently.

        When ``timeout`` is not given, it is read from ``server_cfg``'s
        ``timeout_sec`` (falling back to ``_DEFAULT_INVOKE_TIMEOUT_SEC``),
        so servers whose tools legitimately run long can opt into a
        longer budget without every caller having to know about it.
        """
        if timeout is None:
            timeout = _resolve_invoke_timeout(server_cfg)
        worker = self._get_worker(server_name, server_cfg)
        try:
            return worker.invoke(tool_name, arguments, timeout)
        except _WorkerDeadError:
            # Subprocess crashed mid-call: retry once with a fresh worker
            # so a transient server failure does not poison the cache.
            debug_log(
                f"MCP worker '{server_name}' died; restarting and retrying once",
                "mcp",
            )
            self._drop_worker(server_name, worker)
            worker = self._get_worker(server_name, server_cfg)
            return worker.invoke(tool_name, arguments, timeout)

    def list_tools(
        self, server_name: str, server_cfg: Dict[str, Any],
        timeout: Optional[float] = None,
        *, stop_requested: Callable[[], bool] | None = None,
    ) -> Any:
        """List tools on the named server, reusing the persistent session.

        Routes discovery through the same worker used for tool calls so
        that the subprocess started during discovery is the one that
        services subsequent ``call_tool`` requests. This avoids the
        startup cost of spawning the server twice (once for discovery,
        once for the first invocation).

        ``timeout`` bounds the ``list_tools`` round trip (not setup). When
        not given, it is read from ``server_cfg``'s ``timeout_sec``
        (falling back to ``_DEFAULT_INVOKE_TIMEOUT_SEC``), mirroring the
        same override behaviour as ``invoke()`` — a server whose
        subprocess is slow to spin up (justifying a longer
        ``timeout_sec``) needs that same budget for discovery, not just
        for subsequent tool invocations.
        """
        if timeout is None:
            timeout = _resolve_invoke_timeout(server_cfg)
        worker = self._get_worker(server_name, server_cfg, stop_requested=stop_requested)
        try:
            return worker.list_tools(timeout, stop_requested=stop_requested)
        except _WorkerDeadError:
            debug_log(
                f"MCP worker '{server_name}' died during list_tools; restarting",
                "mcp",
            )
            self._drop_worker(server_name, worker)
            worker = self._get_worker(server_name, server_cfg, stop_requested=stop_requested)
            return worker.list_tools(timeout, stop_requested=stop_requested)

    def _get_worker(
        self, server_name: str, server_cfg: Dict[str, Any],
        *, stop_requested: Callable[[], bool] | None = None,
    ) -> "_ServerWorker":
        """Serialise one server's lifecycle without holding the registry lock.

        Starting workers are registered before setup, so shutdown owns them
        even while their session handshake is pending.
        """
        with self._workers_lock:
            if self.closed:
                raise _WorkerDeadError("Persistent MCP runtime is closed")
            server_lock = self._server_locks.setdefault(server_name, threading.Lock())
        with server_lock:
            if stop_requested is not None and stop_requested():
                raise concurrent.futures.CancelledError
            with self._workers_lock:
                if self.closed:
                    raise _WorkerDeadError("Persistent MCP runtime is closed")
                existing = self._workers.get(server_name)
                if existing is not None and existing.alive and existing.config == server_cfg:
                    return existing
            if existing is not None:
                existing.shutdown()
                if not existing.stopped:
                    raise _WorkerDeadError(f"MCP server '{server_name}' is still closing")
            with self._workers_lock:
                if self.closed:
                    raise _WorkerDeadError("Persistent MCP runtime is closed")
                loop = self._loop
                if loop is None:
                    raise RuntimeError("Persistent MCP runtime event loop is not available")
                worker = _ServerWorker(loop, server_name, server_cfg)
                self._workers[server_name] = worker
            try:
                worker.start(stop_requested=stop_requested)
                with self._workers_lock:
                    if self.closed or self._workers.get(server_name) is not worker:
                        raise _WorkerDeadError("Persistent MCP runtime closed during startup")
                return worker
            except BaseException:
                try:
                    worker.shutdown()
                except Exception as error:
                    debug_log(
                        f"MCP worker '{server_name}' startup cleanup error: {type(error).__name__}", 'mcp'
                    )
                with self._workers_lock:
                    if worker.stopped and self._workers.get(server_name) is worker:
                        del self._workers[server_name]
                raise

    def _drop_worker(self, server_name: str, expected_worker: "_ServerWorker") -> None:
        """Retire only the failed instance, preserving a newer session."""
        with self._workers_lock:
            server_lock = self._server_locks.get(server_name)
        if server_lock is None:
            return
        with server_lock:
            with self._workers_lock:
                worker = self._workers.get(server_name)
                if worker is not expected_worker:
                    return
            worker.shutdown()
            with self._workers_lock:
                if worker.stopped and self._workers.get(server_name) is worker:
                    del self._workers[server_name]

    def shutdown(self) -> None:
        # Concurrent callers join the same complete teardown.
        with self._shutdown_lock:
            with self._workers_lock:
                if self.closed:
                    return
                self.closed = True
                workers = list(self._workers.values())
                self._workers.clear()
            for worker in workers:
                try:
                    worker.shutdown()
                except Exception as error:
                    debug_log(
                        f"MCP worker '{worker._server_name}' shutdown error: {error}", 'mcp'
                    )
            loop = self._loop
            if loop is not None:
                try:
                    loop.call_soon_threadsafe(loop.stop)
                except Exception as error:
                    debug_log(f"MCP runtime loop.stop error: {error}", 'mcp')
            if self._thread is not None:
                self._thread.join(timeout=_SHUTDOWN_THREAD_JOIN_SEC)
                if self._thread.is_alive():
                    debug_log("MCP runtime thread did not exit within shutdown timeout", 'mcp')


class _WorkerDeadError(RuntimeError):
    """Internal sentinel: the worker's stdio session is no longer servicing
    requests. ``_PersistentMCPRuntime`` catches this to retry once with a
    fresh worker; the public ``MCPClient`` layer wraps it as
    ``MCPServerSessionError`` if it escapes the retry."""


class _ServerWorker:
    """Holds a single stdio session open and dispatches tool calls.

    The worker task lives on the runtime's background loop. Callers from
    other threads enqueue requests with a future for the result.
    Discovery requests can carry a Stop predicate that is checked
    against the worker's lifetime before the request is sent.
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        server_name: str,
        server_cfg: Dict[str, Any],
    ) -> None:
        self._loop = loop
        self._server_name = server_name
        self.config = dict(server_cfg)
        self._queue: Optional[asyncio.Queue] = None
        self._task: Optional[asyncio.Task] = None
        self._ready: concurrent.futures.Future = concurrent.futures.Future()
        self._lifecycle_lock = threading.Lock()
        self._stop_future: Optional[concurrent.futures.Future] = None
        self._setup_future: Optional[concurrent.futures.Future] = None
        self.alive = True
        # ``idle_timeout_sec`` opts in to self-termination after a period
        # of inactivity. ``None`` (default) means the worker stays
        # resident for the runtime's lifetime — required for stateful
        # servers like chrome-devtools-mcp.
        idle = server_cfg.get("idle_timeout_sec")
        if idle is None or isinstance(idle, bool):
            self._idle_timeout = None
        else:
            try:
                self._idle_timeout: Optional[float] = float(idle)
            except (TypeError, ValueError):
                self._idle_timeout = None

    def start(self, *, stop_requested: Callable[[], bool] | None = None) -> None:
        if stop_requested is not None and stop_requested():
            raise concurrent.futures.CancelledError
        async def setup() -> None:
            if not self.alive:
                raise _WorkerDeadError(f"MCP server '{self._server_name}' stopped before startup")
            self._queue = asyncio.Queue()
            self._task = asyncio.ensure_future(self._run(stop_requested))

        with self._lifecycle_lock:
            if not self.alive:
                raise _WorkerDeadError(f"MCP server '{self._server_name}' stopped before startup")
            coroutine = setup()
            try:
                future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
                self._setup_future = future
            except BaseException:
                coroutine.close()
                raise
        _wait_for_discovery(future, 5, stop_requested)
        _wait_for_discovery(self._ready, _SETUP_TIMEOUT_SEC, stop_requested)

    async def _run(self, stop_requested: Callable[[], bool] | None) -> None:
        def startup_cancelled() -> bool:
            return not self.alive or (stop_requested is not None and stop_requested())

        try:
            if startup_cancelled():
                debug_log("MCP transport startup cancelled before command lookup", "mcp")
                raise concurrent.futures.CancelledError
            client = MCPClient({self._server_name: self.config})
            connection = client._connect_stdio(self.config, stop_requested=startup_cancelled)
            # Resolve ClientSession through ``mcp_client`` so tests that
            # monkey-patch ``mcp_client.ClientSession`` reach this path.
            client_session_cls = _mcp_client_module.ClientSession
            t_start = time.monotonic()
            async with connection as (read, write):
                async with client_session_cls(read, write) as session:
                    await session.initialize()
                    if not self._ready.done():
                        self._ready.set_result(True)
                    debug_log(
                        f"MCP persistent session ready: {self._server_name} "
                        f"({time.monotonic() - t_start:.2f}s)",
                        "mcp",
                    )
                    if self._queue is None:
                        # Setup must have created the queue before the
                        # task started. If we somehow get here with no
                        # queue, treat it as a setup failure.
                        raise RuntimeError(
                            "MCP worker queue not initialised before run"
                        )
                    while True:
                        # ``BaseException`` here is intentional: anyio's
                        # task-group cancellation surfaces as
                        # ``BaseExceptionGroup``/``CancelledError`` which
                        # are ``BaseException`` subclasses. Without
                        # catching them the awaiting future would never
                        # be resolved, leaving the caller stuck.
                        try:
                            cmd = await self._queue_get_with_idle()
                        except _IdleTimeout:
                            debug_log(
                                f"MCP worker '{self._server_name}' idle "
                                f"({self._idle_timeout}s); shutting down",
                                "mcp",
                            )
                            return
                        if cmd is None:
                            return
                        kind, payload, fut, request_stopped = cmd
                        try:
                            if request_stopped is not None and (not self.alive or request_stopped()):
                                raise concurrent.futures.CancelledError
                            if kind == "call":
                                tool_name, arguments = payload
                                res = await session.call_tool(
                                    tool_name, arguments or {}
                                )
                            elif kind == "list":
                                res = await session.list_tools()
                            else:
                                raise ValueError(
                                    f"Unknown worker command kind: {kind!r}"
                                )
                            if not fut.done():
                                fut.set_result(res)
                        except BaseException as e:  # noqa: BLE001
                            if not fut.done():
                                fut.set_exception(e)
        except BaseException as e:  # noqa: BLE001
            # Setup or session loop crashed. Surface to ``start()`` if
            # we never signalled readiness; otherwise log and let the
            # finally block notify any in-flight callers.
            if not self._ready.done():
                self._ready.set_exception(e)
            else:
                debug_log(
                    f"MCP persistent session '{self._server_name}' exited: {e}",
                    "mcp",
                )
        finally:
            self.alive = False
            # Drain any in-flight requests so callers don't hang forever.
            if self._queue is not None:
                while True:
                    try:
                        cmd = self._queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if cmd is None:
                        continue
                    _, _, fut, _ = cmd
                    if not fut.done():
                        fut.set_exception(
                            _WorkerDeadError(
                                f"MCP server '{self._server_name}' session ended"
                            )
                        )

    async def _queue_get_with_idle(self) -> Any:
        """Await the next command, honouring ``idle_timeout_sec`` if set."""
        if self._queue is None:
            raise RuntimeError("MCP worker queue not initialised")
        if self._idle_timeout is None:
            return await self._queue.get()
        try:
            return await asyncio.wait_for(
                self._queue.get(), timeout=self._idle_timeout
            )
        except asyncio.TimeoutError:
            raise _IdleTimeout()

    def invoke(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]],
        timeout: float,
    ) -> Any:
        """Submit a ``call_tool`` request and wait up to ``timeout`` seconds.

        ``concurrent.futures.TimeoutError`` propagates if the tool genuinely
        takes too long. If the worker died after we enqueued (queue drained
        without resolving our future), the timeout is converted to
        ``_WorkerDeadError`` so the runtime retry path can take over.
        """
        return self._submit(("call", (tool_name, arguments)), timeout)

    def list_tools(self, timeout: float, *, stop_requested: Callable[[], bool] | None = None) -> Any:
        """Submit a ``list_tools`` request through the persistent session."""
        return self._submit(("list", None), timeout, stop_requested=stop_requested)

    def _submit(self, cmd: Any, timeout: float, *, stop_requested: Callable[[], bool] | None = None) -> Any:
        if stop_requested is not None and stop_requested():
            raise concurrent.futures.CancelledError
        if not self.alive:
            raise _WorkerDeadError(
                f"MCP server '{self._server_name}' is not alive"
            )
        queue = self._queue
        if queue is None:
            raise _WorkerDeadError(
                f"MCP server '{self._server_name}' queue not initialised"
            )
        kind, payload = cmd
        fut: concurrent.futures.Future = concurrent.futures.Future()
        def enqueue() -> None:
            # Session retirement and queue admission share the loop, so a
            # request cannot land behind the worker's final queue drain.
            if not self.alive:
                fut.set_exception(_WorkerDeadError(
                    f"MCP server '{self._server_name}' retired before request admission"
                ))
                return
            queue.put_nowait((kind, payload, fut, stop_requested))

        try:
            self._loop.call_soon_threadsafe(enqueue)
        except RuntimeError as error:
            raise _WorkerDeadError(
                f"MCP server '{self._server_name}' event loop is unavailable"
            ) from error
        try:
            return _wait_for_discovery(fut, timeout, stop_requested)
        except concurrent.futures.TimeoutError:
            # A stopped loop may never run scheduled admission. A retired
            # worker still signals session loss rather than a tool timeout.
            if not self.alive:
                raise _WorkerDeadError(
                    f"MCP server '{self._server_name}' died while servicing call"
                ) from None
            raise

    @property
    def stopped(self) -> bool:
        """Whether this instance cannot create or retain session resources."""
        return (
            not self.alive
            and (self._setup_future is None or self._setup_future.done())
            and (self._task is None or self._task.done())
        )

    def shutdown(self) -> None:
        """Join session cleanup, including setup admitted before stopping."""
        async def stop() -> None:
            if not self._ready.done():
                self._ready.set_exception(
                    _WorkerDeadError(f"MCP server '{self._server_name}' stopped during startup")
                )
            task = self._task
            if task is None or task.done():
                return
            if self._queue is not None:
                self._queue.put_nowait(None)
            _, pending = await asyncio.wait({task}, timeout=_SHUTDOWN_GRACE_SEC)
            if pending:
                if not task.cancelling():
                    task.cancel()
                _, pending = await asyncio.wait({task}, timeout=_SHUTDOWN_CLEANUP_SEC)
                if pending:
                    debug_log(
                        f"MCP worker '{self._server_name}' cleanup exceeded its deadline", 'mcp'
                    )

        try:
            with self._lifecycle_lock:
                self.alive = False
                if self._stop_future is None:
                    coroutine = stop()
                    try:
                        self._stop_future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
                    except BaseException:
                        coroutine.close()
                        raise
                future = self._stop_future
            future.result(timeout=_SHUTDOWN_GRACE_SEC + _SHUTDOWN_CLEANUP_SEC + 1)
        except Exception as error:
            debug_log(
                f"MCP worker '{self._server_name}' shutdown error: {type(error).__name__}", 'mcp'
            )


class _IdleTimeout(Exception):
    """Internal signal: the idle timeout elapsed without activity."""
