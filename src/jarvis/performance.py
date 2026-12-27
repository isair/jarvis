"""Central per-request performance tracking for Jarvis replies.

Every user-facing request gets its own :class:`PerformanceRecord`.  Timings
are collected with :func:`time.perf_counter`; components that did not run
remain ``skipped`` with zero milliseconds.  A record is only published after
it has been finished, and TTS playback completion is only reported after the
audio process has actually exited.

The dashboard and the daemon are separate processes, so the tracker writes a
small atomic snapshot (latest record plus the last 20 summaries) and a JSONL
log.  No user text is stored: only durations, counts and status information.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

COMPONENTS: tuple[str, ...] = (
    "ptt_recording",
    "stt",
    "routing",
    "memory",
    "planner",
    "tool_execution",
    "llm_generation",
    "tts_synthesis",
    "audio_download",
    "playback",
)

_COMPONENT_ALIASES = {
    "tts_synthesis": "tts_synthesis_ms",
    "audio_download": "audio_download_ms",
    "playback": "playback_ms",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _default_store_path() -> Path:
    override = os.environ.get("JARVIS_PERF_STORE")
    if override:
        return Path(override).expanduser()
    return Path(tempfile.gettempdir()) / "jarvis_performance.json"


def _default_log_path() -> Path:
    override = os.environ.get("JARVIS_PERF_LOG")
    if override:
        return Path(override).expanduser()
    return Path(tempfile.gettempdir()) / "jarvis_performance.jsonl"


def _round_ms(value: Optional[float]) -> Optional[int]:
    if value is None:
        return None
    return int(round(max(0.0, value)))


class PerformanceRecord:
    """Mutable, request-scoped timing record.

    A record is safe to share with the TTS worker thread: all updates are
    locked and each request owns exactly one record.  Components may be
    accumulated (for example one TTS chunk after another) while individual
    phase events remain available for the detailed view/log.
    """

    def __init__(self, request_id: Optional[str] = None, *,
                 persist: bool = True,
                 tracker: Optional["PerformanceTracker"] = None) -> None:
        self.request_id = request_id or uuid.uuid4().hex
        self.persist = persist
        self._tracker = tracker
        self._lock = threading.RLock()
        self._started_at = time.perf_counter()
        self._started_iso = _now_iso()
        self._finished_at: Optional[float] = None
        self._stt_end_at: Optional[float] = None
        self._text_ready_at: Optional[float] = None
        self._playback_start_at: Optional[float] = None
        self._playback_end_at: Optional[float] = None
        self._visible_at: Optional[float] = None
        self.status = "running"
        self.speech_outcome: Optional[str] = None
        self.error_type: Optional[str] = None
        self.characters = 0
        self.words = 0
        self._components: dict[str, dict[str, Any]] = {
            name: {"ms": 0.0, "status": "skipped", "calls": 0}
            for name in COMPONENTS
        }
        self._events: list[dict[str, Any]] = []
        self._active: dict[str, float] = {}
        self._finished = False

    # ── phase collection ────────────────────────────────────────────────
    def _component(self, name: str) -> dict[str, Any]:
        if name not in self._components:
            self._components[name] = {"ms": 0.0, "status": "skipped", "calls": 0}
        return self._components[name]

    def _status_combine(self, name: str, status: str) -> None:
        component = self._component(name)
        if status == "failed":
            component["status"] = "failed"
        elif status == "partial":
            if component["status"] not in ("failed", "partial"):
                component["status"] = "partial"
        elif component["status"] == "skipped":
            component["status"] = "completed"

    def add_phase(self, name: str, duration_ms: float,
                  status: str = "completed") -> None:
        """Record an already-measured duration (used for TTS chunks)."""
        if name not in COMPONENTS:
            return
        with self._lock:
            self._component(name)["ms"] += max(0.0, float(duration_ms))
            self._component(name)["calls"] += 1
            self._status_combine(name, status)
            self._events.append({
                "component": name,
                "start_ms": None,
                "end_ms": None,
                "ms": _round_ms(duration_ms),
                "status": status,
            })

    def start_phase(self, name: str) -> None:
        if name not in COMPONENTS:
            return
        with self._lock:
            # Nested/overlapping sections for the same component are not
            # expected; keep the outermost start instead of mixing clocks.
            if name in self._active:
                return
            self._active[name] = time.perf_counter()

    def stop_phase(self, name: str, status: str = "completed") -> None:
        with self._lock:
            started = self._active.pop(name, None)
            if started is None:
                return
            duration_ms = (time.perf_counter() - started) * 1000.0
            self._component(name)["ms"] += duration_ms
            self._component(name)["calls"] += 1
            self._status_combine(name, status)
            self._events.append({
                "component": name,
                "start_ms": _round_ms(started),
                "end_ms": _round_ms(time.perf_counter()),
                "ms": _round_ms(duration_ms),
                "status": status,
            })

    @contextmanager
    def section(self, name: str):
        """Time a named section and always close its phase."""
        self.start_phase(name)
        try:
            yield self
        except Exception:
            self.stop_phase(name, "failed")
            raise
        else:
            self.stop_phase(name, "completed")

    def measure(self, name: str, func: Callable[..., Any], *args: Any,
                **kwargs: Any) -> Any:
        """Run ``func`` while accumulating time under ``name``."""
        self.start_phase(name)
        try:
            result = func(*args, **kwargs)
        except Exception:
            self.stop_phase(name, "failed")
            raise
        else:
            self.stop_phase(name, "completed")
            return result

    # ── lifecycle markers ───────────────────────────────────────────────
    def mark_stt_end(self) -> None:
        with self._lock:
            if self._stt_end_at is None:
                self._stt_end_at = time.perf_counter()

    def mark_text_ready(self, text: str) -> None:
        with self._lock:
            self._text_ready_at = time.perf_counter()
            self.characters = len(text)
            self.words = len(text.split())

    def mark_visible(self) -> None:
        """Mark when the reply text reached the UI/consumer.

        Replies are finalized before speech starts, so by default the visible
        marker equals the text-ready marker.  Callers that display text earlier
        can call this to make the distinction explicit.
        """
        with self._lock:
            if self._visible_at is None:
                self._visible_at = self._text_ready_at or time.perf_counter()

    def mark_playback_start(self) -> None:
        with self._lock:
            if self._playback_start_at is None:
                self._playback_start_at = time.perf_counter()

    def mark_playback_end(self) -> None:
        with self._lock:
            self._playback_end_at = time.perf_counter()

    # ── derived values ──────────────────────────────────────────────────
    @property
    def _reference_at(self) -> float:
        return self._stt_end_at if self._stt_end_at is not None else self._started_at

    @property
    def response_ms(self) -> Optional[int]:
        with self._lock:
            if self._text_ready_at is None:
                return None
            return _round_ms((self._text_ready_at - self._reference_at) * 1000.0)

    @property
    def first_speech_ms(self) -> Optional[int]:
        with self._lock:
            if self._playback_start_at is None:
                return None
            return _round_ms((self._playback_start_at - self._reference_at) * 1000.0)

    @property
    def total_response_ms(self) -> Optional[int]:
        with self._lock:
            # Never present an unfinished/cancelled playback as a successful
            # total response time.
            if self._playback_end_at is None or self.status != "completed":
                return None
            return _round_ms((self._playback_end_at - self._reference_at) * 1000.0)

    @property
    def total_request_ms(self) -> Optional[int]:
        with self._lock:
            end = self._finished_at if self._finished_at is not None else time.perf_counter()
            return _round_ms((end - self._started_at) * 1000.0)

    @property
    def first_visible_ms(self) -> Optional[int]:
        with self._lock:
            anchor = self._visible_at or self._text_ready_at
            if anchor is None:
                return None
            return _round_ms((anchor - self._reference_at) * 1000.0)

    def component_ms(self, name: str) -> int:
        with self._lock:
            return _round_ms(self._component(name)["ms"])

    def component_status(self, name: str) -> str:
        with self._lock:
            return self._component(name)["status"]

    @property
    def is_finished(self) -> bool:
        with self._lock:
            return self._finished

    # ── finalisation ────────────────────────────────────────────────────
    def finish(self, status: str = "completed",
              error_type: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            if self._finished:
                return self._build_locked()
            self.status = status
            self._finished_at = time.perf_counter()
            self._finished = True
            if error_type is not None:
                self.error_type = error_type
            data = self._build_locked()
        if self.persist and self._tracker is not None:
            self._tracker.publish(self, data)
        return data

    def _build_locked(self) -> dict[str, Any]:
        components = {
            name: {
                "ms": _round_ms(data["ms"]),
                "status": data["status"],
                "calls": data["calls"],
            }
            for name, data in self._components.items()
        }
        flat = {
            _COMPONENT_ALIASES.get(name, name): values["ms"]
            for name, values in components.items()
        }
        return {
            "request_id": self.request_id,
            "status": self.status,
            "speech_outcome": self.speech_outcome,
            "error_type": self.error_type,
            "started_at": self._started_iso,
            "finished_at": _now_iso() if self._finished_at is not None else None,
            "characters": self.characters,
            "words": self.words,
            "components": components,
            **flat,
            "response_ms": self.response_ms,
            "first_speech_ms": self.first_speech_ms,
            "total_response_ms": self.total_response_ms,
            "total_request_ms": self.total_request_ms,
            "first_visible_ms": self.first_visible_ms,
            "events": list(self._events),
        }

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            if self._finished:
                return self._build_locked()
            # Live/incomplete view: totals are intentionally unavailable.
            data = self._build_locked()
            data["status"] = self.status
            return data


class PerformanceTracker:
    """Owns the shared latest/history snapshot and JSONL log."""

    def __init__(self, store_path: Optional[Path] = None,
                 log_path: Optional[Path] = None,
                 history_size: int = 20) -> None:
        self.store_path = Path(store_path or _default_store_path())
        self.log_path = Path(log_path or _default_log_path())
        self.history_size = history_size
        self._lock = threading.Lock()
        self._history: deque[dict[str, Any]] = deque(maxlen=history_size)
        self._active: dict[str, PerformanceRecord] = {}

    def start(self, *, persist: bool = True) -> PerformanceRecord:
        record = PerformanceRecord(persist=persist, tracker=self)
        with self._lock:
            self._active[record.request_id] = record
        return record

    def publish(self, record: PerformanceRecord, data: dict[str, Any]) -> None:
        if not record.persist:
            return
        summary = {
            "request_id": record.request_id,
            "status": data.get("status"),
            "response_ms": data.get("response_ms"),
            "first_speech_ms": data.get("first_speech_ms"),
            "total_response_ms": data.get("total_response_ms"),
            "total_request_ms": data.get("total_request_ms"),
            "first_visible_ms": data.get("first_visible_ms"),
            "characters": data.get("characters"),
            "words": data.get("words"),
        }
        with self._lock:
            self._history.append(summary)
            payload = {
                "latest": data,
                "history": list(self._history),
                "averages": self._averages_locked(),
                "updated_at": _now_iso(),
            }
            try:
                self._write_json(payload)
            except OSError:
                # Telemetry must never break a reply.
                pass
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(data, ensure_ascii=False) + "\n")
            except OSError:
                pass

    def _averages_locked(self) -> dict[str, Any]:
        completed = [item for item in self._history
                     if item.get("status") == "completed"]
        def average(key: str) -> Optional[int]:
            values = [item[key] for item in completed if item.get(key) is not None]
            return _round_ms(sum(values) / len(values)) if values else None
        return {
            "count": len(completed),
            "response_ms": average("response_ms"),
            "first_speech_ms": average("first_speech_ms"),
            "total_response_ms": average("total_response_ms"),
            "total_request_ms": average("total_request_ms"),
        }

    def _write_json(self, payload: dict[str, Any]) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.store_path.with_suffix(self.store_path.suffix + ".tmp")
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, self.store_path)

    def latest(self) -> Optional[dict[str, Any]]:
        try:
            return json.loads(self.store_path.read_text(encoding="utf-8")).get("latest")
        except (OSError, ValueError):
            return None

    def snapshot(self) -> dict[str, Any]:
        try:
            return json.loads(self.store_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"latest": None, "history": [], "averages": {}}


_tracker: Optional[PerformanceTracker] = None
_tracker_lock = threading.Lock()


def get_performance_tracker() -> PerformanceTracker:
    global _tracker
    with _tracker_lock:
        if _tracker is None:
            _tracker = PerformanceTracker()
        return _tracker


def start_performance_request(*, persist: bool = True) -> PerformanceRecord:
    return get_performance_tracker().start(persist=persist)


def finish_performance_request(record: PerformanceRecord,
                              status: str = "completed",
                              error_type: Optional[str] = None) -> dict[str, Any]:
    return record.finish(status=status, error_type=error_type)