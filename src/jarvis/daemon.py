"""
Jarvis Voice Assistant Daemon

Main orchestrator that coordinates listening, reply generation, and output.
"""

from __future__ import annotations
import sys
import os
import time
import signal
import threading
import json
import contextlib

# Fix OpenBLAS threading crash in bundled apps (must be before numpy imports)
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

from .utils.console import configure_utf8_streams


# Bundled output is prepared by the desktop entry point.
if sys.platform == 'win32' and not getattr(sys, 'frozen', False):
    configure_utf8_streams(sys)

from typing import Optional

from .config import load_settings
from .memory.db import Database
from .memory.conversation import DialogueMemory, update_diary_from_dialogue_memory
from .output.tts import create_tts_engine
from .tools.registry import initialize_mcp_tools
from .debug import debug_log
from .performance import finish_performance_request, start_performance_request
from .listening.listener import VoiceListener
from .listening.stt_manager import STTManager
from .listening.ptt_engine import PushToTalkEngine, PTTState
from .utils.location import get_location_context, is_location_available


def _start_tts_engine(tts) -> None:
    """Start local speech output and report its runtime availability."""
    if not tts.enabled:
        print("  🔇 TTS disabled", flush=True)
        return
    tts.start()
    if tts.enabled:
        print("✅ TTS engine started", flush=True)
    else:
        print("  ⚠️ Speech output unavailable. Check the voice model settings and restart Jarvis.", flush=True)


# Central STT registry: exactly one Vosk and one Whisper instance.
_global_stt_manager: Optional[STTManager] = None
_global_ptt_engine: Optional[PushToTalkEngine] = None
_last_ptt_init_error: Optional[BaseException] = None
_ptt_init_lock = threading.Lock()

# Global instances for coordination between modules
_global_dialogue_memory: Optional[DialogueMemory] = None
_global_stop_requested: bool = False
_warm_profile_graph_listener = None  # registered callback, kept for shutdown unregister
_global_tts_engine = None  # TTS engine reference for face animation polling
_global_dictation_engine = None  # Dictation engine reference for history UI
_global_task_manager = None
# OpenRGB RGB integration (Phase 31)
_global_rgb_manager: Optional[object] = None
_openrgb_server_manager: Optional[object] = None
_rgb_audio_visualizer: Optional[object] = None
_rgb_start_lock = threading.Lock()
_pending_rgb_color: Optional[str] = None
# Config + DB booted by main(). Shared by the voice listener and the text-chat
# submission path so voice and text are one conversation against one store.
_global_cfg = None
_global_db = None
_global_voice_listener = None

# Shutdown timeout for diary update (shorter than normal to allow reasonable quit time)
# Desktop app's stop_daemon() should wait at least this long + buffer
SHUTDOWN_DIARY_TIMEOUT_SEC = 45.0

# Callbacks for desktop app to receive diary update progress
# Set by desktop app before calling request_stop()
_diary_update_callbacks: dict = {
    "on_token": None,  # Callable[[str], None] - called for each LLM token
    "on_status": None,  # Callable[[str], None] - called for status updates
    "on_chunks": None,  # Callable[[List[str]], None] - called with pending chunks
    "on_complete": None,  # Callable[[bool], None] - called when done (success/fail)
}

# One query at a time: voice and text share this lock so they cannot race the
# dialogue memory. Held for the duration of a single reply-engine run.
_chat_query_lock = threading.Lock()

# Per-query cancellation flag for the text-chat path. Set by
# ``cancel_active_chat_query`` (the chat window's Stop button), checked by the
# chat worker after ``run_reply_engine`` returns so the reply is dropped
# instead of displayed. This is distinct from ``request_stop`` (daemon
# lifecycle shutdown) — cancelling a chat query must not tear down the voice
# assistant.
_chat_cancel_event: Optional[threading.Event] = None

# Chat IPC protocol prefixes - desktop app intercepts lines starting with these.
# __CHAT__:        daemon -> desktop (event stream, mirrors DIARY_IPC_PREFIX)
# __CHAT_QUERY__:  desktop -> daemon (query submission, read from stdin)
CHAT_IPC_PREFIX = "__CHAT__:"
CHAT_QUERY_IPC_PREFIX = "__CHAT_QUERY__:"
# Cancellation travels the same way a submission does. In subprocess
# mode the query runs here, in the daemon, whose module globals are a
# different instance from the desktop app's: calling the cancel
# function over there sets a flag nobody in this process reads.
CHAT_CANCEL_IPC_PREFIX = "__CHAT_CANCEL__"
# Session control (subprocess mode): new session (bare line), rewind to a
# user turn, and restore an archived session. All operate on the daemon's
# shared dialogue memory, which is where the conversation actually lives.
CHAT_NEW_SESSION_IPC_PREFIX = "__CHAT_NEW_SESSION__"
CHAT_REWIND_IPC_PREFIX = "__CHAT_REWIND__:"
CHAT_RESTORE_IPC_PREFIX = "__CHAT_RESTORE__:"
VOICE_PAUSE_IPC_PREFIX = "__VOICE_PAUSE__:"
VOICE_STATUS_IPC_PREFIX = "__VOICE_STATUS__:"
PTT_PRESS_IPC_PREFIX = "__PTT_PRESS__:"
PTT_RELEASE_IPC_PREFIX = "__PTT_RELEASE__:"
PTT_CONFIRM_IPC_PREFIX = "__PTT_CONFIRM__:"
PTT_MODE_IPC_PREFIX = "__PTT_MODE__:"
PTT_STATUS_IPC_PREFIX = "__PTT_STATUS__:"
PTT_TRANSCRIPT_IPC_PREFIX = "__PTT_TRANSCRIPT__:"
PTT_ERROR_IPC_PREFIX = "__PTT_ERROR__:"


def set_voice_listening_paused(paused: bool) -> Optional[bool]:
    """Apply a user capture pause, returning None when no live voice path exists."""
    if not isinstance(paused, bool):
        raise ValueError("Voice pause requires a Boolean")
    voice = _global_voice_listener
    if voice is None or _global_stop_requested or not voice.is_alive() or voice._should_stop:
        return None
    voice.set_capture_paused('user', paused)
    return voice.is_capture_paused('user')


def handle_voice_pause_stdin_line(line: str) -> bool:
    """Apply a validated capture request and acknowledge its applied state."""
    if not line.startswith(VOICE_PAUSE_IPC_PREFIX):
        return False
    import json
    try:
        payload = json.loads(line[len(VOICE_PAUSE_IPC_PREFIX):])
        if not isinstance(payload, dict) or not isinstance(payload.get('paused'), bool):
            raise ValueError("Invalid voice pause state")
        request_id = payload.get('request_id')
        if not isinstance(request_id, str) or not request_id or len(request_id) > 128:
            raise ValueError("Invalid voice pause identity")
        paused = set_voice_listening_paused(payload['paused'])
        _emit_ipc_event(VOICE_STATUS_IPC_PREFIX, 'status', {
            'request_id': request_id, 'available': paused is not None, 'paused': paused,
        }, 'voice_control')
    except Exception as exc:
        debug_log(f"voice pause request rejected ({type(exc).__name__})", 'voice')
    return True

def request_stop() -> None:
    """Request the daemon to stop gracefully."""
    global _global_stop_requested
    engine = _global_ptt_engine
    if engine is not None:
        try:
            engine.shutdown()
        except Exception:
            pass
    _global_stop_requested = True


def set_diary_update_callbacks(
    on_token=None,
    on_status=None,
    on_chunks=None,
    on_complete=None,
) -> None:
    """
    Set callbacks for diary update progress during shutdown.

    These are used by the desktop app to show a live diary update dialog.

    Args:
        on_token: Called with each LLM token as it's generated
        on_status: Called with status messages
        on_chunks: Called with the list of pending conversation chunks
        on_complete: Called when diary update completes (bool = success)
    """
    global _diary_update_callbacks
    _diary_update_callbacks["on_token"] = on_token
    _diary_update_callbacks["on_status"] = on_status
    _diary_update_callbacks["on_chunks"] = on_chunks
    _diary_update_callbacks["on_complete"] = on_complete


def get_pending_diary_chunks() -> list:
    """Get pending conversation chunks from dialogue memory (for UI display only).

    Uses ``get_pending_chunks()`` which discards the atomic snapshot timestamp.
    Do not use the result of this function to drive diary saves — the actual
    save path goes through ``update_diary_from_dialogue_memory``, which calls
    ``get_pending_chunks_with_snapshot()`` internally.
    """
    global _global_dialogue_memory
    if _global_dialogue_memory is None:
        return []
    return _global_dialogue_memory.get_pending_chunks()


def get_hot_window_messages() -> list:
    """Return the current hot-window turns (last ``RECENT_WINDOW_SEC``) as
    ``[{"role": "user"|"assistant", "content": str}, ...]``.

    The chat window seeds its transcript from this on first open so a user who
    has been talking by voice sees recent turns instead of a blank panel. The
    content is already redacted (redaction runs before a turn is added to the
    dialogue memory), so this never leaks raw sensitive input. Returns an empty
    list when the daemon has not booted or the hot window is empty.
    """
    if _global_dialogue_memory is None:
        return []
    return _global_dialogue_memory.get_recent_messages()


def new_chat_session() -> bool:
    """Start a fresh conversation: clear the shared dialogue memory.

    Voice and text share this memory, so a new session resets both. The
    previous conversation is not lost anywhere else — the chat window
    keeps an in-memory archive of its transcript for the session list.
    Nothing is written to disk. Returns False when a query is currently
    running (the engine appends its turns after we clear, resurrecting
    the conversation); the caller should retry after the query finishes.
    """
    global _global_dialogue_memory
    if _global_dialogue_memory is None:
        return False
    if not _chat_query_lock.acquire(blocking=False):
        debug_log("new chat session rejected: a query is in flight", "chat")
        return False
    try:
        _global_dialogue_memory.clear()
        return True
    finally:
        _chat_query_lock.release()


def rewind_chat_to_user(user_index: int) -> bool:
    """Roll the shared dialogue memory back to before a given user turn.

    ``user_index`` is 1-based (the first user message is 1). Every turn
    from that user message on is dropped — including the message itself,
    so the caller can re-submit it and get a fresh reply. Returns True
    when a rewind happened, False when the turn is not in memory or a
    query is currently running (the engine's late turn-append would
    resurrect turns past the rewind point).
    """
    global _global_dialogue_memory
    if _global_dialogue_memory is None:
        return False
    if not _chat_query_lock.acquire(blocking=False):
        debug_log("chat rewind rejected: a query is in flight", "chat")
        return False
    try:
        return _global_dialogue_memory.rewind_before_user_message(user_index)
    finally:
        _chat_query_lock.release()


def set_chat_messages(messages: list) -> bool:
    """Restore an archived session into the shared dialogue memory.

    Used when the chat window switches back to a session from its
    in-memory list. Redaction is applied here, on the daemon side, so the
    diary (written at session end from this memory) never sees raw user
    text even if the window's archive holds it. Returns False when a
    query is currently running (see ``rewind_chat_to_user``).
    """
    global _global_dialogue_memory
    if _global_dialogue_memory is None:
        return False
    if not _chat_query_lock.acquire(blocking=False):
        debug_log("chat restore rejected: a query is in flight", "chat")
        return False
    try:
        from .utils.redact import redact

        scrubbed = []
        for m in messages:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            content = m.get("content")
            if isinstance(role, str) and isinstance(content, str) and role in ("user", "assistant"):
                scrubbed.append({"role": role, "content": redact(content)})
        _global_dialogue_memory.set_messages(scrubbed)
        return True
    finally:
        _chat_query_lock.release()


# Diary IPC protocol prefix - desktop app intercepts lines starting with this
DIARY_IPC_PREFIX = "__DIARY__:"


def _emit_ipc_event(prefix: str, event_type: str, data, debug_tag: str) -> None:
    """Emit a JSON IPC event line to stdout for the desktop app (subprocess mode).

    Shared by the diary and chat event emitters. Builds ``{"type", "data"}``,
    prints ``{prefix}{json}`` with flush, skips debug logging for ``token``
    events to avoid spam, and swallows+logs emit errors so a bad payload never
    crashes the worker.
    """
    import json
    try:
        event = {"type": event_type, "data": data}
        line = f"{prefix}{json.dumps(event)}"
        print(line, flush=True)
        if event_type != "token":  # Don't spam for tokens
            debug_log(f"IPC event emitted: {event_type}", debug_tag)
    except Exception as e:
        debug_log(f"IPC emit error: {e}", debug_tag)


def _emit_diary_event(event_type: str, data) -> None:
    """Emit a diary update event to stdout for IPC with the desktop app.

    Used in subprocess mode where callbacks aren't available. The desktop app
    intercepts these lines and forwards them to the diary dialog.

    Args:
        event_type: One of "chunks", "token", "status", "complete"
        data: Event payload (list for chunks, str for token/status, bool for complete)
    """
    _emit_ipc_event(DIARY_IPC_PREFIX, event_type, data, "diary_ipc")


def _emit_chat_event(event_type: str, data) -> None:
    """Emit a chat event to stdout for IPC with the desktop app (subprocess mode).

    The payload never carries unredacted user text: the caller passes the
    already-redacted query to the ``start`` event.
    """
    _emit_ipc_event(CHAT_IPC_PREFIX, event_type, data, "chat_ipc")


def _notify_chat(event_type: str, data, *, callbacks: dict, use_ipc: bool) -> None:
    """Dispatch a chat event to per-call callbacks and/or the IPC stream.

    ``callbacks`` is the dict of caller-supplied callables (``on_start`` etc.),
    not a module global. ``busy`` takes no argument; all others take ``data``.
    """
    callback_map = {
        "start": "on_start",
        "token": "on_token",
        "tool": "on_tool_call",
        "complete": "on_complete",
        "busy": "on_busy",
    }
    callback_name = callback_map.get(event_type)
    if callbacks and callback_name:
        cb = callbacks.get(callback_name)
        if cb is not None:
            try:
                if event_type == "busy":
                    cb()
                else:
                    cb(data)
            except Exception:
                pass
    if use_ipc:
        _emit_chat_event(event_type, data)


@contextlib.contextmanager
def query_lock():
    """Context manager that acquires the shared voice+text query lock (blocking).

    Used by the voice path so a voice query waits for any in-flight text query
    to finish before running ``run_reply_engine`` against the shared dialogue
    memory. The text path uses a non-blocking acquire (reject-with-busy) in
    ``submit_text_query``; the voice path blocks because voice queries should
    not be silently dropped when text is running.
    """
    _chat_query_lock.acquire()
    try:
        yield
    finally:
        _chat_query_lock.release()


def cancel_active_chat_query() -> None:
    """Cancel the in-flight text-chat query, if any.

    Sets the per-query cancellation flag so the chat worker drops the reply
    when ``run_reply_engine`` returns. Distinct from ``request_stop`` (full
    daemon shutdown): this does not stop the voice listener, save the diary,
    or close the database. Used by the chat window's Stop button.
    """
    global _chat_cancel_event
    if _chat_cancel_event is not None:
        _chat_cancel_event.set()
        debug_log("chat query cancellation requested", "chat")


def _set_rgb_speech_state(state_name: str) -> None:
    """Switch the RGB manager to a speech state, ignoring disabled RGB."""
    manager = globals().get("_global_rgb_manager")
    if manager is None:
        return
    try:
        from .rgb import JarvisRGBState
        manager.set_state(getattr(JarvisRGBState, state_name))
    except Exception as exc:
        debug_log(f"RGB speech state failed: {exc}", "rgb")


def _with_rgb_speech_state(callback, state_name: str):
    """Wrap a speech callback so RGB follows the high-level lifecycle."""
    def _wrapped(*args, **kwargs):
        _set_rgb_speech_state(state_name)
        if callback is not None:
            return callback(*args, **kwargs)
    return _wrapped


def submit_text_query(
    text: str,
    *,
    on_start=None,
    on_token=None,
    on_tool_call=None,
    on_complete=None,
    on_busy=None,
    use_ipc: bool = False,
    on_speech_started=None,
    on_speech_finished=None,
    performance: Optional[Any] = None,
) -> None:
    """Submit a text query to the reply engine (fire-and-forget).

    Runs ``run_reply_engine`` on a worker thread with the daemon's single
    shared TTS engine (when enabled) and the shared global dialogue memory,
    so text and voice are one conversation. Results are delivered via the
    per-call callbacks (bundled mode) and/or ``__CHAT__:`` IPC events
    (subprocess mode).

    A second submission while one is running is rejected with a ``busy``
    event rather than queued. A running query can be cancelled with
    ``cancel_active_chat_query``; the reply is then dropped (``complete(None)``)
    rather than displayed.
    """
    if not text or not text.strip():
        if performance is not None:
            finish_performance_request(performance, "cancelled")
        return

    callbacks = {
        "on_start": on_start,
        "on_token": on_token,
        "on_tool_call": on_tool_call,
        "on_complete": on_complete,
        "on_busy": on_busy,
    }

    dm = _global_dialogue_memory
    cfg = _global_cfg
    db = _global_db
    if dm is None or cfg is None or db is None:
        # Daemon not initialised (e.g. tests that don't boot main()). Fail
        # open with a None complete so the UI doesn't hang.
        if performance is not None:
            finish_performance_request(performance, "cancelled")
        _notify_chat("complete", None, callbacks=callbacks, use_ipc=use_ipc)
        return

    if is_stop_requested():
        # Daemon is shutting down. Don't spawn a worker that may use db after
        # close (bundled) or write to a dead pipe (subprocess).
        if performance is not None:
            finish_performance_request(performance, "cancelled")
        _notify_chat("complete", None, callbacks=callbacks, use_ipc=use_ipc)
        return

    # One query at a time: voice and text share the lock.
    if not _chat_query_lock.acquire(blocking=False):
        if performance is not None:
            finish_performance_request(performance, "cancelled")
        _notify_chat("busy", None, callbacks=callbacks, use_ipc=use_ipc)
        debug_log("chat query rejected: another query is running", "chat")
        return

    if is_stop_requested():
        _chat_query_lock.release()
        if performance is not None:
            finish_performance_request(performance, "cancelled")
        _notify_chat("complete", None, callbacks=callbacks, use_ipc=use_ipc)
        debug_log("chat query rejected during shutdown admission", "chat")
        return

    # Per-query cancellation flag. The Stop button sets this so the worker
    # drops the reply instead of displaying it.
    global _chat_cancel_event
    cancel_event = threading.Event()
    _chat_cancel_event = cancel_event
    record = performance if performance is not None else start_performance_request()
    finalized = False

    def _finish(status: str, error_type: Optional[str] = None) -> None:
        nonlocal finalized
        if finalized:
            return
        finish_performance_request(record, status, error_type)
        finalized = True

    def _worker() -> None:
        status = "failed"
        error_type = None
        try:
            # The text is already recognized/submitted, so STT is complete.
            # PTT supplies a record that has its own STT marker.
            record.mark_stt_end()
            # Snapshot the redacted query for the start event. ``run_reply_engine``
            # redacts internally too; we mirror that here so the IPC stream and
            # the UI never carry raw user text even if the engine hasn't run yet.
            # Done inside the worker's try/except so a redaction failure fails
            # open (complete(None)) and the shared lock is released in finally
            # rather than leaking and blocking every future submission.
            from .utils.redact import redact, scrub_secrets
            display_query = redact(text)
            print(f'⌨️ Typed: "{display_query}"', flush=True)
            _notify_chat("start", display_query, callbacks=callbacks, use_ipc=use_ipc)
            from .reply.engine import run_reply_engine
            tts = _global_tts_engine
            tts_enabled = bool(tts is not None and getattr(tts, "enabled", False))
            if tts_enabled:
                device = (getattr(tts, "audio_device", None)
                          or getattr(tts, "output_device", None) or "default")
                print(f"[TTS] engine selected: {type(tts).__name__}; "
                      f"audio output device: {device}", flush=True)
            else:
                print("[TTS] disabled; replying with text only", flush=True)

            def _default_speech_started() -> None:
                print("[TTS] synthesis started", flush=True)
                print("[TTS] playback started", flush=True)

            def _default_speech_finished(outcome: str) -> None:
                suffix = "finished" if outcome == "completed" else f"failed: {outcome}"
                print(f"[TTS] playback {suffix}", flush=True)

            speech_started = on_speech_started
            speech_finished = on_speech_finished
            if tts_enabled:
                if speech_started is None:
                    # Preserve caller-provided callbacks (tests/voice paths)
                    # and wrap only the internal defaults so RGB follows the
                    # high-level reply lifecycle. Engine-level playback
                    # callbacks remain installed separately as well.
                    speech_started = _with_rgb_speech_state(
                        _default_speech_started, "SPEAKING"
                    )
                if speech_finished is None:
                    speech_finished = _with_rgb_speech_state(
                        _default_speech_finished, "IDLE"
                    )

            reply = run_reply_engine(
                db=db,
                cfg=cfg,
                tts=tts,
                text=text,
                dialogue_memory=dm,
                language=None,
                quiet=True,
                spoken_output=tts_enabled,
                cancel_event=cancel_event,
                on_speech_started=speech_started,
                on_speech_finished=speech_finished,
                performance=record,
            )
            if reply:
                print(f"[TTS] response received ({len(reply)} chars)", flush=True)
            if cancel_event.is_set() or reply is None:
                status = "cancelled"
                reply = None
            elif reply == "Meine KI-Verbindung ist gerade nicht verfügbar.":
                status = "failed"
                error_type = "LLMServerError"
            else:
                outcome = record.speech_outcome or (
                    "completed" if tts_enabled else "disabled"
                )
                if outcome in ("completed", "disabled"):
                    status = "completed"
                elif outcome == "partial":
                    status = "partial"
                elif outcome in ("cancelled", "interrupted"):
                    status = "cancelled"
                else:
                    status = "failed"
            if reply:
                logged_reply = "\n".join(
                    "  " + line for line in scrub_secrets(reply).splitlines()
                )
                print(f"\n🤖 Jarvis\n{logged_reply}\n", flush=True)
            _finish(status)
            _notify_chat("complete", reply, callbacks=callbacks, use_ipc=use_ipc)
        except Exception as exc:
            status = "failed"
            error_type = type(exc).__name__
            debug_log(f"chat query worker error: {exc}", "chat")
            _finish(status, error_type)
            try:
                _notify_chat("complete", None, callbacks=callbacks, use_ipc=use_ipc)
            except Exception:
                pass
        finally:
            if not finalized:
                _finish("failed" if status == "failed" else "cancelled")
            global _chat_cancel_event
            if _chat_cancel_event is cancel_event:
                _chat_cancel_event = None
            _chat_query_lock.release()

    try:
        threading.Thread(target=_worker, name="jarvis-chat-query", daemon=True).start()
    except Exception:
        # If thread spawning fails, release the lock so future queries work.
        _finish("cancelled")
        _chat_cancel_event = None
        _chat_query_lock.release()
        _notify_chat("complete", None, callbacks=callbacks, use_ipc=use_ipc)


def _ptt_ack(request_id, action: str, ok: bool = True, error: str | None = None) -> None:
    debug_log(f"[PTT-IPC] response sent id={request_id} action={action} ok={ok}", "ptt")
    try:
        print("__PTT_ACK__:" + json.dumps({
            "id": request_id, "action": action, "ok": ok, "error": error,
        }, ensure_ascii=False), flush=True)
    except Exception:
        pass


def _ptt_payload(line: str, prefix: str) -> dict:
    raw = line[len(prefix):].strip()
    if not raw:
        return {}
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {"value": value}
    except Exception:
        return {}


def handle_ptt_press_stdin_line(line: str) -> bool:
    if not line.startswith(PTT_PRESS_IPC_PREFIX):
        return False
    payload = _ptt_payload(line, PTT_PRESS_IPC_PREFIX)
    request_id = payload.get("request_id")
    debug_log(f"[PTT-IPC] request received id={request_id} action=press", "ptt")
    engine = _ensure_ptt_engine()
    if engine is None:
        _ptt_ack(request_id, "press", ok=False, error="no PTT engine")
        debug_log("[PTT-IPC] press rejected: no PTT engine", "ptt")
        return True
    _ptt_ack(request_id, "press", ok=True)
    debug_log(f"[PTT-IPC] request accepted id={request_id} action=press", "ptt")
    engine.press()
    debug_log("[PTT-ENGINE] press accepted", "ptt")
    return True


def handle_ptt_release_stdin_line(line: str) -> bool:
    if not line.startswith(PTT_RELEASE_IPC_PREFIX):
        return False
    payload = _ptt_payload(line, PTT_RELEASE_IPC_PREFIX)
    request_id = payload.get("request_id")
    debug_log(f"[PTT-IPC] request received id={request_id} action=release", "ptt")
    engine = _ensure_ptt_engine()
    if engine is None:
        _ptt_ack(request_id, "release", ok=False, error="no PTT engine")
        return True
    _ptt_ack(request_id, "release", ok=True)
    debug_log(f"[PTT-IPC] request accepted id={request_id} action=release", "ptt")
    engine.release()
    debug_log("[PTT-ENGINE] release accepted", "ptt")
    return True


def handle_ptt_confirm_stdin_line(line: str) -> bool:
    if not line.startswith(PTT_CONFIRM_IPC_PREFIX):
        return False
    payload = _ptt_payload(line, PTT_CONFIRM_IPC_PREFIX)
    request_id = payload.get("request_id")
    phase = str(payload.get("phase", ""))
    debug_log(f"[PTT-IPC] request received id={request_id} action=confirm phase={phase}", "ptt")
    engine = _ensure_ptt_engine()
    if engine is None or not phase:
        _ptt_ack(request_id, "confirm", ok=False, error="invalid confirm")
        return True
    _ptt_ack(request_id, "confirm", ok=True)
    engine.confirm(phase)
    return True


def handle_ptt_mode_stdin_line(line: str) -> bool:
    if not line.startswith(PTT_MODE_IPC_PREFIX):
        return False
    payload = _ptt_payload(line, PTT_MODE_IPC_PREFIX)
    request_id = payload.get("request_id")
    mode = str(payload.get("mode", "wake_word"))
    debug_log(f"[PTT-IPC] request received id={request_id} action=mode mode={mode}", "ptt")
    engine = _ensure_ptt_engine()
    if engine is None:
        _ptt_ack(request_id, "mode", ok=False, error="no PTT engine")
        return True
    _ptt_ack(request_id, "mode", ok=True)
    engine.set_mode(mode)
    return True


def _emit_ptt_event(event_type: str, data) -> None:
    """Emit a PTT status/transcript/error event to the desktop app.

    Also updates the OpenRGB state manager when enabled.
    """
    try:
        prefix = {
            "status": PTT_STATUS_IPC_PREFIX,
            "transcript": PTT_TRANSCRIPT_IPC_PREFIX,
            "error": PTT_ERROR_IPC_PREFIX,
        }.get(event_type)
        if prefix is None:
            return
        print(f"{prefix}{json.dumps(data, ensure_ascii=False)}", flush=True)

        # RGB state update (best-effort, never blocks)
        if _global_rgb_manager is not None:
            try:
                from jarvis.rgb import JarvisRGBState
                state_value = data.get("state", "")
                mapping = {
                    "idle": JarvisRGBState.IDLE,
                    "listening": JarvisRGBState.LISTENING,
                    "thinking": JarvisRGBState.THINKING,
                    "speaking": JarvisRGBState.SPEAKING,
                    "error": JarvisRGBState.ERROR,
                    "transcribing": JarvisRGBState.THINKING,
                    "activation_sound": JarvisRGBState.LISTENING,
                    "deactivation_sound": JarvisRGBState.THINKING,
                }
                rgb_state = mapping.get(state_value)
                if rgb_state is not None:
                    _global_rgb_manager.set_state(rgb_state)
            except Exception:
                pass
    except Exception:
        pass


def _log_ptt_init_state(stage: str) -> None:
    cfg = globals().get("_global_cfg")
    manager = globals().get("_global_stt_manager")
    thread = globals().get("_global_voice_listener")
    print(
        f"  [PTT-INIT] {stage}: config={type(cfg).__name__}/"
        f"{cfg is not None}, manager={type(manager).__name__}/"
        f"{isinstance(manager, STTManager)}, voice_thread={type(thread).__name__}",
        flush=True,
    )
    debug_log(
        f"[PTT-INIT] {stage}: config={type(cfg).__name__} "
        f"manager={type(manager).__name__} thread={type(thread).__name__}",
        "ptt",
    )


RGB_COLOR_IPC_PREFIX = "__RGB_COLOR__:"
RGB_STATUS_IPC_PREFIX = "__RGB_STATUS__:"


def handle_rgb_color_stdin_line(line: str) -> bool:
    """Apply a core-theme color sent by the desktop app (subprocess mode)."""
    if not line.startswith(RGB_COLOR_IPC_PREFIX):
        return False
    color = line[len(RGB_COLOR_IPC_PREFIX):].strip()
    global _pending_rgb_color
    if _global_rgb_manager is None:
        # The desktop may change the theme before RGB initialization; keep
        # the latest color and apply it once the manager exists.
        _pending_rgb_color = color
        print(f"{RGB_STATUS_IPC_PREFIX}"
              f"{{\"ok\": true, \"pending\": true, \"base_color\": \"{color}\"}}", flush=True)
        return True
    try:
        _global_rgb_manager.set_base_color(color)
        print(f"{RGB_STATUS_IPC_PREFIX}"
              f"{{\"ok\": true, \"base_color\": \"{color}\"}}", flush=True)
    except Exception as exc:
        print(f"{RGB_STATUS_IPC_PREFIX}"
              f"{{\"ok\": false, \"error\": \"{exc}\"}}", flush=True)
    return True


def handle_rgb_status_stdin_line(line: str) -> bool:
    """Return the RGB manager status as JSON on stdin."""
    if line != "__RGB_STATUS__":
        return False
    if _global_rgb_manager is None:
        enabled = bool(
            _global_cfg is not None
            and getattr(_global_cfg, "rgb_enabled", False)
        )
        if not enabled:
            print(f"{RGB_STATUS_IPC_PREFIX}"
                  f"{{\"enabled\": false, \"connected\": false}}", flush=True)
            return True
        # The server or the RGB stack failed to start. Return the status file
        # written by the startup path so the GUI shows the real error, not a
        # false "disabled" or "connected" state.
        try:
            from jarvis.rgb.status import read_status

            status = read_status()
        except Exception:
            status = None
        if status is None:
            status = {
                "enabled": True,
                "connected": False,
                "running": False,
                "state": "idle",
                "devices": [],
                "device_count": 0,
                "base_color": "",
                "audio_level": 0.0,
                "last_error": "OpenRGB server is not ready",
                "protocol_version": 0,
                "device_details": [],
            }
        print(f"{RGB_STATUS_IPC_PREFIX}{json.dumps(status)}", flush=True)
        return True
    try:
        print(f"{RGB_STATUS_IPC_PREFIX}{json.dumps(_global_rgb_manager.get_status())}", flush=True)
    except Exception as exc:
        print(f"{RGB_STATUS_IPC_PREFIX}"
              f"{{\"error\": \"{exc}\"}}", flush=True)
    return True


RGB_TEST_COLOR_IPC_PREFIX = "__RGB_TEST_COLOR__:"
RGB_RECONNECT_IPC_PREFIX = "__RGB_RECONNECT__"


def handle_rgb_test_color_stdin_line(line: str) -> bool:
    """Apply a test/core color sent by the desktop app."""
    if not line.startswith(RGB_TEST_COLOR_IPC_PREFIX):
        return False
    color = line[len(RGB_TEST_COLOR_IPC_PREFIX):].strip()
    if _global_rgb_manager is None:
        print(f"{RGB_STATUS_IPC_PREFIX}"
              f"{{\"ok\": false, \"error\": \"RGB disabled\"}}", flush=True)
        return True
    try:
        _global_rgb_manager.set_base_color(color)
        print(f"{RGB_STATUS_IPC_PREFIX}"
              f"{{\"ok\": true, \"base_color\": \"{color}\"}}", flush=True)
    except Exception as exc:
        print(f"{RGB_STATUS_IPC_PREFIX}"
              f"{{\"ok\": false, \"error\": \"{exc}\"}}", flush=True)
    return True


def handle_rgb_reconnect_stdin_line(line: str) -> bool:
    """Request a non-blocking RGB reconnect from the desktop app."""
    if line != RGB_RECONNECT_IPC_PREFIX:
        return False
    if _global_rgb_manager is None:
        cfg = _global_cfg
        if cfg is None or not getattr(cfg, "rgb_enabled", False):
            print(f"{RGB_STATUS_IPC_PREFIX}"
                  f"{{\"ok\": false, \"error\": \"RGB disabled\"}}", flush=True)
            return True

    def _reconnect():
        try:
            if _global_rgb_manager is None:
                # The server may have been unavailable at startup. Retry the
                # bounded server wait once, then create/start the RGB stack.
                if not _ensure_rgb_manager_for_reconnect():
                    print(f"{RGB_STATUS_IPC_PREFIX}"
                          f"{{\"ok\": false, \"error\": "
                          f"\"OpenRGB server is not available\"}}", flush=True)
                    return
                ok = True
            else:
                ok = _global_rgb_manager.reconnect()
            import json
            status = _global_rgb_manager.get_status()
            print(f"{RGB_STATUS_IPC_PREFIX}" + json.dumps({"ok": ok, **status}), flush=True)
        except Exception as exc:
            print(f"{RGB_STATUS_IPC_PREFIX}"
                  f"{{\"ok\": false, \"error\": \"{exc}\"}}", flush=True)

    threading.Thread(target=_reconnect, daemon=True).start()
    return True


def _write_rgb_disabled_status(error: str | None = None) -> None:
    """Write a disabled/error status so the GUI never shows stale data."""
    try:
        from jarvis.rgb.status import write_status

        write_status({
            "enabled": False,
            "connected": False,
            "running": False,
            "state": "idle",
            "devices": [],
            "device_count": 0,
            "base_color": "",
            "audio_level": 0.0,
            "last_error": error or "RGB disabled",
            "protocol_version": 0,
            "device_details": [],
        })
    except Exception:
        pass


def _write_rgb_unavailable_status(error: str, base_color: str = "") -> None:
    """Write an enabled-but-disconnected status so the GUI never lies."""
    try:
        from jarvis.rgb.status import write_status

        write_status({
            "enabled": True,
            "connected": False,
            "running": False,
            "state": "idle",
            "devices": [],
            "device_count": 0,
            "base_color": base_color,
            "audio_level": 0.0,
            "last_error": error,
            "protocol_version": 0,
            "device_details": [],
        })
    except Exception:
        pass


def _install_rgb_tts_callbacks() -> None:
    """Wire TTS playback start/end to the RGB manager, if one exists."""
    global _global_rgb_manager
    if _global_rgb_manager is None:
        return
    tts = _global_tts_engine
    if tts is None or not hasattr(tts, "set_playback_callbacks"):
        return
    try:
        from jarvis.rgb import JarvisRGBState

        def _on_speech_start(request, duration):
            """TTS playback started -> SPEAKING state."""
            if _global_rgb_manager is not None:
                _global_rgb_manager.set_state(JarvisRGBState.SPEAKING)

        def _on_speech_end(request, outcome):
            """TTS playback finished -> back to IDLE."""
            if _global_rgb_manager is not None:
                _global_rgb_manager.set_state(JarvisRGBState.IDLE)

        # _QueuedSpeech.set_playback_callbacks expects two callables
        # matching _PlaybackStart/_PlaybackEnd signatures.
        tts.set_playback_callbacks(_on_speech_start, _on_speech_end)
    except Exception as exc:
        debug_log(f"RGB TTS audio callback setup failed: {exc}", "rgb")


def _start_rgb_components(cfg, theme_name: str, base_color: str) -> bool:
    """Create, start and wire the RGB manager/visualizer for cfg.

    The OpenRGB server must already be ready before this is called. Returns
    False and writes an error status if manager/visualizer startup fails.
    """
    global _global_rgb_manager, _rgb_audio_visualizer, _pending_rgb_color
    try:
        from jarvis.rgb import RGBAudioVisualizer, RGBConfig, RGBStateManager

        device_fragments = list(getattr(cfg, "rgb_devices", []) or [])
        if not device_fragments:
            device_fragments = ["HyperX", "ROCCAT"]

        _global_rgb_manager = RGBStateManager(
            RGBConfig(
                enabled=True,
                host=getattr(cfg, "rgb_host", "127.0.0.1"),
                port=int(getattr(cfg, "rgb_port", 6742)),
                devices=device_fragments,
                base_color_hex=base_color,
                global_brightness=int(getattr(cfg, "rgb_brightness", 80)),
                animation_speed=float(getattr(cfg, "rgb_animation_speed", 1.0)),
                audio_reaction=bool(getattr(cfg, "rgb_audio_reaction", True)),
                test_mode=bool(getattr(cfg, "rgb_test_mode", False)),
            )
        )
        _global_rgb_manager.start()

        # Apply a theme color that arrived before RGB initialization.
        if _pending_rgb_color:
            try:
                _global_rgb_manager.set_base_color(_pending_rgb_color)
            except Exception:
                pass
            _pending_rgb_color = None

        # Feed the visualizer from the actual TTS engine level. No
        # desktop audio monitor and no synthetic fallback.
        def _tts_audio_level():
            engine = _global_tts_engine
            if engine is None or not hasattr(engine, "get_audio_level"):
                return 0.0
            return float(engine.get_audio_level() or 0.0)

        _rgb_audio_visualizer = RGBAudioVisualizer(
            _global_rgb_manager,
            audio_provider=_tts_audio_level,
        )
        _rgb_audio_visualizer.start()
        print(
            f"🎨 OpenRGB RGB integration started "
            f"(theme {theme_name}, base {base_color})",
            flush=True,
        )
        debug_log("OpenRGB RGB integration started", "rgb")
        return True
    except Exception as exc:
        _global_rgb_manager = None
        _rgb_audio_visualizer = None
        _write_rgb_unavailable_status(f"RGB init failed: {exc}", base_color)
        print(
            f"  ⚠️ OpenRGB RGB unavailable: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        debug_log(f"OpenRGB RGB init failed: {exc}", "rgb")
        return False


def _ensure_rgb_manager_for_reconnect() -> bool:
    """Ensure the RGB stack exists, starting the server if needed.

    Used by the manual reconnect action when the daemon started before the
    OpenRGB server was ready. This is a user-initiated retry, not an automatic
    restart loop.
    """
    global _global_rgb_manager, _openrgb_server_manager
    cfg = _global_cfg
    if cfg is None or not getattr(cfg, "rgb_enabled", False):
        return False
    if _global_rgb_manager is not None:
        return True

    if _openrgb_server_manager is None:
        from jarvis.rgb.openrgb_lifecycle import OpenRGBServerManager
        _openrgb_server_manager = OpenRGBServerManager(
            host=getattr(cfg, "rgb_host", "127.0.0.1"),
            port=int(getattr(cfg, "rgb_port", 6742)),
        )

    with _rgb_start_lock:
        if _global_rgb_manager is not None:
            return True
        from jarvis.core_themes import core_hex, resolve_core_theme
        theme_name = resolve_core_theme(
            getattr(cfg, "ui_core_theme", None)
            or getattr(cfg, "core_theme", None)
            or getattr(cfg, "ai_core_theme", None)
        )
        base_color = core_hex(theme_name)
        status = _openrgb_server_manager.ensure_running()
        if not status.ready:
            _write_rgb_unavailable_status(status.message)
            print(
                f"  ⚠️ OpenRGB server unavailable: {status.message}",
                flush=True,
            )
            debug_log(f"OpenRGB server unavailable: {status.message}", "rgb")
            return False
        if not _start_rgb_components(cfg, theme_name, base_color):
            return False
        _install_rgb_tts_callbacks()
        return True


def _stop_rgb_stack() -> None:
    """Stop RGB updates, close the SDK connection and stop our server.

    Safe to call repeatedly; globals are cleared so a second shutdown pass
    (smoke-test cleanup plus the daemon finally block) does not repeat stops.
    """
    global _global_rgb_manager, _rgb_audio_visualizer, _openrgb_server_manager
    if _rgb_audio_visualizer is not None:
        try:
            _rgb_audio_visualizer.stop()
        except Exception:
            pass
    if _global_rgb_manager is not None:
        try:
            _global_rgb_manager.stop()
        except Exception:
            pass
        debug_log("OpenRGB RGB integration stopped", "rgb")
    if _openrgb_server_manager is not None:
        try:
            _openrgb_server_manager.stop()
        except Exception as exc:
            debug_log(f"OpenRGB server stop failed: {exc}", "rgb")
    _global_rgb_manager = None
    _rgb_audio_visualizer = None
    _openrgb_server_manager = None


def _on_rgb_ptt_state(state_value: str) -> None:
    """PTT state callback -> update OpenRGB state manager."""
    if _global_rgb_manager is None:
        return
    try:
        from jarvis.rgb import JarvisRGBState
        # _set_state in PushToTalkEngine already maps PTTState values to
        # lowercase Jarvis state names before invoking this callback.
        mapping = {
            "idle": JarvisRGBState.IDLE,
            "listening": JarvisRGBState.LISTENING,
            "thinking": JarvisRGBState.THINKING,
            "speaking": JarvisRGBState.SPEAKING,
            "error": JarvisRGBState.ERROR,
        }
        rgb_state = mapping.get(str(state_value).lower())
        if rgb_state is not None:
            _global_rgb_manager.set_state(rgb_state)
    except Exception:
        pass


def _create_ptt_engine(voice_thread) -> None:
    """Create the single daemon-owned PTT engine.

    Returns None and logs the real reason when initialization is impossible.
    The engine is stored on the daemon global so stdin handlers, status
    emissions and shutdown all use the same instance.
    """
    global _global_ptt_engine, _last_ptt_init_error, _global_stt_manager
    if _global_ptt_engine is not None:
        print("  🟢 PTT engine already ready", flush=True)
        return
    with _ptt_init_lock:
        if _global_ptt_engine is not None:
            print("  🟢 PTT engine already ready", flush=True)
            return
        _log_ptt_init_state("before engine creation")
        if _global_cfg is None or isinstance(_global_cfg, str):
            print("  ⏳ PTT init waiting: daemon config not available/valid", flush=True)
            debug_log("[PTT-INIT] waiting for daemon config", "ptt")
            return
        if _global_stt_manager is None:
            # The manager is created during daemon startup; recover only a
            # genuinely missing reference without creating a second manager
            # when one already exists in the STTManager singleton.
            try:
                _global_stt_manager = STTManager.instance(_global_cfg)
                print("  [PTT-INIT] recovered missing STTManager singleton", flush=True)
            except Exception as exc:
                print(f"  [PTT-INIT] cannot obtain STTManager: {type(exc).__name__}: {exc}", flush=True)
                debug_log(f"[PTT-INIT] cannot obtain STTManager: {exc}", "ptt")
                return
        if not isinstance(_global_stt_manager, STTManager):
            print(
                "  [PTT-INIT] ERROR: STTManager is not an STTManager instance: "
                f"{type(_global_stt_manager).__name__}",
                flush=True,
            )
            debug_log("[PTT-INIT] STTManager has wrong type", "ptt")
            return
        if voice_thread is not None and not hasattr(voice_thread, "set_capture_paused"):
            print(
                "  [PTT-INIT] ERROR: voice_thread lacks capture control: "
                f"{type(voice_thread).__name__}",
                flush=True,
            )
            debug_log("[PTT-INIT] voice thread invalid", "ptt")
            return

        print("  [PTT-INIT] STTManager instance available", flush=True)
        print("  [PTT-INIT] creating engine", flush=True)
        try:
            _global_ptt_engine = PushToTalkEngine(
                _global_cfg,
                _global_stt_manager,
                voice_thread,
                emit=_emit_ptt_event,
                tts=get_tts_engine(),
                rgb_callback=_on_rgb_ptt_state,
            )
            _last_ptt_init_error = None
            print("  [PTT-INIT] engine ready", flush=True)
            debug_log("[PTT-INIT] engine ready", "ptt")
        except Exception as exc:
            _global_ptt_engine = None
            _last_ptt_init_error = exc
            print(f"  [PTT-INIT] failed: {type(exc).__name__}: {exc}", flush=True)
            import traceback
            traceback.print_exc()
            debug_log(f"[PTT-INIT] failed: {type(exc).__name__}: {exc}", "ptt")


def _ensure_ptt_engine() -> Optional[PushToTalkEngine]:
    """Lazy safety net: create the engine if startup initialization did not."""
    global _last_ptt_init_error
    if _global_ptt_engine is not None:
        return _global_ptt_engine
    if _global_cfg is None or isinstance(_global_cfg, str):
        print("  [PTT-INIT] waiting for valid daemon config before PTT request", flush=True)
        debug_log("[PTT-INIT] waiting for daemon config", "ptt")
        return None
    print("  [PTT-INIT] retrying initialization", flush=True)
    _create_ptt_engine(globals().get("_global_voice_listener"))
    if _global_ptt_engine is None and _last_ptt_init_error is not None:
        print(f"  [PTT-INIT] retry failed: {type(_last_ptt_init_error).__name__}: {_last_ptt_init_error}", flush=True)
    return _global_ptt_engine


def handle_chat_query_stdin_line(line: str) -> bool:
    """Parse a stdin line as a chat-query submission (subprocess mode).

    Returns True if the line was a ``__CHAT_QUERY__:`` line and was handled
    (whether or not the query was accepted). Returns False for any other
    line, so the caller can still apply SHUTDOWN / EOF semantics.
    """
    line = line.strip()
    if not line.startswith(CHAT_QUERY_IPC_PREFIX):
        return False
    import json
    try:
        payload = json.loads(line[len(CHAT_QUERY_IPC_PREFIX):])
        text = payload.get("text", "")
    except Exception:
        debug_log("malformed __CHAT_QUERY__ line ignored", "chat_ipc")
        return True
    # Reject non-string payloads (e.g. {"text":[1]}) so a hostile or buggy
    # writer can't crash the stdin monitor via submit_text_query's str API.
    if not isinstance(text, str):
        debug_log("__CHAT_QUERY__ text payload is not a string, ignored", "chat_ipc")
        return True
    # In subprocess mode the reply comes back via __CHAT__: events on stdout.
    submit_text_query(text, use_ipc=True)
    return True


def handle_chat_cancel_stdin_line(line: str) -> bool:
    """Parse a stdin line as a chat-query cancellation (subprocess mode).

    Returns True when the line was a cancel instruction and was handled,
    False for anything else so the caller can apply its own semantics.
    Cancelling with nothing in flight is a no-op, not an error: the user
    can press Stop after the engine has already returned.
    """
    if line.strip() != CHAT_CANCEL_IPC_PREFIX:
        return False
    cancel_active_chat_query()
    return True


def handle_chat_new_session_stdin_line(line: str) -> bool:
    """Parse a stdin line as a chat new-session instruction (subprocess mode).

    Returns True when the line was the new-session instruction and was
    handled, False otherwise so the caller can apply its own semantics.
    """
    if line.strip() != CHAT_NEW_SESSION_IPC_PREFIX:
        return False
    new_chat_session()
    return True


def handle_chat_rewind_stdin_line(line: str) -> bool:
    """Parse a stdin line as a chat rewind instruction (subprocess mode).

    Payload is ``{"user_index": N}`` with N 1-based. Returns True when
    the line was a rewind instruction and was handled (whether or not a
    rewind actually happened), False for anything else.
    """
    line = line.strip()
    if not line.startswith(CHAT_REWIND_IPC_PREFIX):
        return False
    import json
    try:
        payload = json.loads(line[len(CHAT_REWIND_IPC_PREFIX):])
        user_index = int(payload.get("user_index"))
    except Exception:
        debug_log("malformed __CHAT_REWIND__ line ignored", "chat_ipc")
        return True
    if user_index < 1:
        debug_log("__CHAT_REWIND__ user_index out of range, ignored", "chat_ipc")
        return True
    rewind_chat_to_user(user_index)
    return True


def handle_chat_restore_stdin_line(line: str) -> bool:
    """Parse a stdin line as a session-restore instruction (subprocess mode).

    Payload is ``{"messages": [{"role", "content"}, ...]}``. Returns True
    when the line was a restore instruction and was handled (even if the
    payload was malformed), False for anything else.
    """
    line = line.strip()
    if not line.startswith(CHAT_RESTORE_IPC_PREFIX):
        return False
    import json
    try:
        payload = json.loads(line[len(CHAT_RESTORE_IPC_PREFIX):])
        messages = payload.get("messages", [])
    except Exception:
        debug_log("malformed __CHAT_RESTORE__ line ignored", "chat_ipc")
        return True
    if not isinstance(messages, list):
        debug_log("__CHAT_RESTORE__ messages not a list, ignored", "chat_ipc")
        return True
    set_chat_messages(messages)
    return True


def wait_for_chat_worker(timeout_sec: float = 5.0) -> bool:
    """Wait for an in-flight chat worker to finish, bounded.

    Shutdown runs the final diary pass and closes the database. A worker
    that started just before the stop request is still inside
    ``run_reply_engine`` with that connection open, so closing it under
    them raises on a closed SQLite handle, and the diary pass races their
    writes to dialogue memory.

    Returns True when the worker finished (or none was running), False on
    timeout. A timeout does not release ownership of the query's resources;
    final cleanup must still acquire the shared query lock.
    """
    acquired = _chat_query_lock.acquire(timeout=timeout_sec)
    if acquired:
        _chat_query_lock.release()
        return True
    debug_log(
        f"chat worker still running after {timeout_sec}s; retaining resources until it drains",
        "chat",
    )
    return False


def is_stop_requested() -> bool:
    """Check if a stop has been requested."""
    return _global_stop_requested


def get_tts_engine():
    """Get the global TTS engine for speaking state polling (used by face widget)."""
    return _global_tts_engine


def get_dictation_engine():
    """Get the global dictation engine (used by desktop app for history window)."""
    return _global_dictation_engine


def _create_task_service(db, cfg, dialogue_memory):
    """Allocate task resources only when background work is enabled."""
    if not cfg.background_tasks_enabled:
        debug_log("background task service disabled", "tasks")
        return None
    from .tasks import TaskManager
    return TaskManager(db=db, cfg=cfg, dialogue_memory=dialogue_memory,
                       event_callback=_emit_task_event)


def submit_task(prompt: str) -> str:
    """Submit a prompt from an interactive desktop client."""
    if _global_cfg is None or not _global_cfg.background_tasks_enabled:
        raise RuntimeError("Background tasks are disabled")
    if _global_task_manager is None:
        raise RuntimeError("Task service is not ready")
    return _global_task_manager.submit(prompt)


def cancel_task(task_id: str) -> bool:
    """Cancel a queued task, or mark a running task as cancelled."""
    if (_global_cfg is None or not _global_cfg.background_tasks_enabled
            or _global_task_manager is None):
        return False
    return _global_task_manager.cancel(task_id)


def handle_task_stdin_line(line: str) -> bool:
    """Handle a local task command and acknowledge correlated submissions."""
    if not line.startswith("TASK:"):
        return False
    request_id = None
    try:
        command = json.loads(line[5:])
        if not isinstance(command, dict):
            raise ValueError("Task command must be an object")
        request_id = command.get("request_id")
        if not isinstance(request_id, str) or not 0 < len(request_id) <= 128:
            request_id = None
        action = command.get("action")
        if action == "submit":
            if request_id is None or not isinstance(command.get("prompt"), str):
                raise ValueError("Task submission needs a request identity and text")
            task_id = submit_task(command["prompt"])
            _emit_task_event({"type": "submission", "request_id": request_id,
                              "accepted": True, "task_id": task_id})
        elif action == "cancel":
            if not isinstance(command.get("id"), str):
                raise ValueError("Task cancellation needs an identity")
            cancel_task(command["id"])
        else:
            raise ValueError("Unknown task command")
    except Exception as exc:
        debug_log(f"invalid task command ({type(exc).__name__})", "tasks")
        if request_id is not None:
            from .utils.redact import redact
            _emit_task_event({"type": "submission", "request_id": request_id,
                              "accepted": False, "error": redact(str(exc))})
    return True


def _emit_task_event(event: dict) -> None:
    from .tasks import TASK_EVENT_PREFIX
    print(f"{TASK_EVENT_PREFIX}{json.dumps(event, ensure_ascii=False)}", flush=True)


def _install_signal_handlers() -> None:
    """Ensure signals like Ctrl+Break trigger clean shutdown."""
    def _raise_keyboard_interrupt(_signum, _frame):
        raise KeyboardInterrupt()

    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _raise_keyboard_interrupt)
            except Exception:
                pass


def _check_and_update_diary(
    db: Database, cfg, verbose: bool = False, force: bool = False, timeout_sec: Optional[float] = None,
    use_callbacks: bool = False, use_ipc: bool = False
) -> None:
    """Check if diary should be updated and perform batch update if needed.

    Args:
        timeout_sec: Optional override for LLM timeout. If None, uses cfg.llm_chat_timeout_sec.
                    During shutdown, a shorter timeout is used to allow graceful quit.
        use_callbacks: If True, uses the global diary update callbacks for UI updates.
        use_ipc: If True, emits diary events to stdout for IPC with desktop app (subprocess mode).
    """
    global _global_dialogue_memory, _diary_update_callbacks

    debug_log(f"diary update check: force={force}, verbose={verbose}", "memory")

    # Helper to safely call callbacks and/or emit IPC events
    def _notify(event_type: str, data):
        # Map event types to callback names
        callback_map = {"chunks": "on_chunks", "status": "on_status", "token": "on_token", "complete": "on_complete"}
        callback_name = callback_map.get(event_type)

        # Call callback if set (bundled mode)
        if use_callbacks and callback_name and _diary_update_callbacks.get(callback_name):
            try:
                _diary_update_callbacks[callback_name](data)
            except Exception:
                pass

        # Emit IPC event (subprocess mode)
        if use_ipc:
            _emit_diary_event(event_type, data)

    if _global_dialogue_memory is None:
        debug_log("diary update skipped: dialogue_memory is None", "memory")
        _notify("complete", False)
        return

    try:
        should_update = force or _global_dialogue_memory.should_update_diary()
        debug_log(f"diary update: should_update={should_update}, force={force}", "memory")

        if should_update:
            # Display-only: get a snapshot of pending chunks to notify the UI.
            # The atomic snapshot for the actual save is captured inside
            # update_diary_from_dialogue_memory via get_pending_chunks_with_snapshot().
            pending_chunks = _global_dialogue_memory.get_pending_chunks()
            debug_log(f"diary update: found {len(pending_chunks)} pending chunks", "memory")

            if not pending_chunks:
                debug_log("diary update skipped: no pending chunks", "memory")
                _notify("complete", False)
                return

            # Notify about chunks and status
            _notify("chunks", pending_chunks)
            _notify("status", "Writing diary entry...")

            if verbose:
                try:
                    print("📝 Updating your diary. Please wait… (don't press Ctrl+C again)", file=sys.stderr, flush=True)
                except Exception:
                    pass

            source_app = "stdin" if cfg.use_stdin else "voice"
            effective_timeout = timeout_sec if timeout_sec is not None else cfg.llm_chat_timeout_sec

            # Create token handler that notifies via callback and/or IPC
            # For IPC mode, batch tokens to avoid overwhelming the receiver
            token_buffer = []
            last_flush_time = [time.time()]  # Use list for closure mutability
            TOKEN_FLUSH_INTERVAL = 0.1  # Flush every 100ms

            def on_token_handler(token: str):
                if use_callbacks:
                    # Callbacks can handle individual tokens (same process)
                    _notify("token", token)
                elif use_ipc:
                    # IPC mode: batch tokens to reduce event frequency
                    token_buffer.append(token)
                    now = time.time()
                    if now - last_flush_time[0] >= TOKEN_FLUSH_INTERVAL:
                        if token_buffer:
                            _emit_diary_event("token", "".join(token_buffer))
                            token_buffer.clear()
                        last_flush_time[0] = now

            # Only use token handler if we have callbacks or IPC enabled
            on_token = on_token_handler if (use_callbacks or use_ipc) else None

            # Graph best-child picker is a one-digit classification — a fast-tier
            # job, so placement runs on the small model instead of paging in the
            # big chat model for every fact.
            from .llm import resolve_model, Tier
            graph_picker_model = resolve_model(cfg, Tier.FAST)

            summary_id = update_diary_from_dialogue_memory(
                db=db,
                dialogue_memory=_global_dialogue_memory,
                cfg=cfg,
                source_app=source_app,
                voice_debug=cfg.voice_debug,
                timeout_sec=effective_timeout,
                force=force,
                on_token=on_token,
                thinking=getattr(cfg, 'llm_thinking_enabled', False),
                graph_picker_model=graph_picker_model,
            )

            # Flush any remaining tokens in IPC mode
            if use_ipc and token_buffer:
                _emit_diary_event("token", "".join(token_buffer))
                token_buffer.clear()

            if summary_id:
                debug_log(f"diary updated from dialogue memory: id={summary_id}", "memory")
                _notify("complete", True)
            else:
                debug_log("diary update from dialogue memory failed", "memory")
                _notify("complete", False)

            if verbose:
                try:
                    if summary_id:
                        print("✅ Diary update finished.", file=sys.stderr, flush=True)
                    else:
                        print("⚠️ Diary update failed. Shutting down anyway.", file=sys.stderr, flush=True)
                except Exception:
                    pass
        else:
            # No update needed
            _notify("complete", False)
    except Exception as e:
        debug_log(f"diary update check error: {e}", "memory")
        _notify("complete", False)


def main(smoke_test: bool = False) -> None:
    """Main daemon entry point.

    The per-user OS lock covers initialisation, the event loop and cleanup.
    Contenders return before any runtime globals or stop flags are changed.

    Args:
        smoke_test: If True, initialise all components, print a success
            marker, and return without entering the main event loop.
            Used by CI smoke tests to verify the build is not broken.
    """
    global _global_voice_listener
    from .daemon_lock import acquire_daemon_lock, lock_holder_pid, release_daemon_lock

    lock = acquire_daemon_lock()
    if lock is None:
        pid = lock_holder_pid()
        print(
            f"⚠️ Another Jarvis daemon is already running{f' (pid {pid})' if pid else ''}. "
            "Stop it before starting Jarvis again.",
            flush=True,
        )
        debug_log("daemon start refused: another daemon holds the lock", "jarvis")
        if smoke_test:
            raise RuntimeError("Another Jarvis daemon is already running; smoke initialisation was not performed")
        return
    try:
        _run_daemon(smoke_test)
    finally:
        _global_voice_listener = None
        release_daemon_lock(lock)


def _run_daemon(smoke_test: bool = False) -> None:
    """Initialise and run the daemon while holding its single-instance lock."""
    global _global_dialogue_memory, _global_stop_requested, _global_tts_engine, _global_dictation_engine
    global _global_task_manager
    global _warm_profile_graph_listener
    global _global_voice_listener
    global _global_rgb_manager
    global _openrgb_server_manager
    global _rgb_audio_visualizer
    global _pending_rgb_color

    # The lock prevents contenders from resetting a stopping runtime.
    _global_stop_requested = False

    _install_signal_handlers()

    from . import get_version
    version, release_channel = get_version()
    print(f"📦 Jarvis {version} ({release_channel})", flush=True)

    cfg = load_settings()
    from .config import get_config_path
    print(f"📋 Config file: {get_config_path()}", flush=True)
    print(f"🧠 Using chat model: {cfg.llm_chat_model}", flush=True)
    print(f"🔗 LLM base URL: {cfg.llm_base_url}", flush=True)
    from .tools.builtin.timer import initialise_timer_manager
    timer_manager = initialise_timer_manager()
    db = Database(cfg.db_path, cfg.sqlite_vss_path)

    # Expose cfg + db so the text-chat submission path shares the same store
    # and config as the voice listener (one conversation, one config).
    global _global_cfg, _global_db
    _global_cfg = cfg
    _global_db = db

    debug_log("daemon started", "jarvis")
    print("✓ Daemon started", flush=True)
    stt_engine = str(getattr(cfg, "stt_engine", "vosk") or "vosk").lower()
    if stt_engine == "whisper":
        print(f"🎤 Using whisper model: {cfg.whisper_model}", flush=True)
    else:
        print("🎤 STT engine: Home Assistant Vosk (Wyoming)", flush=True)

    # MCP preflight: discover and cache external MCP tools
    mcps = getattr(cfg, "mcps", {}) or {}
    if mcps:
        print(f"📡 Discovering MCP tools from {len(mcps)} server(s)...", flush=True)
        try:
            mcp_tools, mcp_errors = initialize_mcp_tools(mcps, verbose=False)

            # Group tools by server for display
            tools_by_server: dict = {}
            for tool_name in mcp_tools.keys():
                if "__" in tool_name:
                    server_name = tool_name.split("__")[0]
                    if server_name not in tools_by_server:
                        tools_by_server[server_name] = []
                    tools_by_server[server_name].append(tool_name)

            for server_name in mcps.keys():
                count = len(tools_by_server.get(server_name, []))
                if count > 0:
                    print(f"  ✅ {server_name}: {count} tools available", flush=True)
                elif server_name in mcp_errors:
                    print(f"  ❌ {server_name}: {mcp_errors[server_name]}", flush=True)
                else:
                    print(f"  ⚠️ {server_name}: no tools discovered", flush=True)

            debug_log(f"MCP tools cached: {len(mcp_tools)} total", "mcp")
        except Exception as e:
            debug_log(f"MCP discovery failed: {e}", "mcp")
            print(f"  ⚠️ MCP discovery failed: {e}", flush=True)
    else:
        print("📡 No MCP servers configured", flush=True)

    # Initialize dialogue memory with timeout
    print("💾 Initializing dialogue memory...", flush=True)
    _global_dialogue_memory = DialogueMemory(
        inactivity_timeout=cfg.dialogue_memory_timeout,
        max_interactions=20
    )
    print("✓ Dialogue memory initialized", flush=True)

    # Wire the conversation-scoped warm-profile cache to graph mutations.
    # When the User or Directives branch is mutated mid-conversation, the
    # cached warm profile is dropped so the next reply rebuilds it from
    # the current graph state. World-branch writes (typical webSearch
    # extractions) do not touch warm profile, so they are ignored.
    try:
        from .memory.graph import (
            BRANCH_DIRECTIVES,
            BRANCH_USER,
            register_graph_mutation_listener,
        )

        _wp_relevant_branches = {BRANCH_USER, BRANCH_DIRECTIVES}

        # Read the DialogueMemory ref through the module global at fire
        # time, not via closure capture, so a future singleton swap (tests
        # or hot-reload) routes invalidation to the live instance instead
        # of the freed one.
        def _invalidate_wp_on_graph_mutation(*, action, node_id, branch):
            del action, node_id  # Only the branch matters for warm-profile filtering.
            if branch not in _wp_relevant_branches:
                return
            dm = _global_dialogue_memory
            if dm is None:
                return
            try:
                dm.invalidate_warm_profile()
                debug_log(
                    f"warm profile invalidated by {branch} graph mutation",
                    "memory",
                )
            except Exception as exc:
                debug_log(
                    f"warm profile invalidation failed (non-fatal): {exc}",
                    "memory",
                )

        # If a previous run left a listener registered (re-entry without
        # full process restart), drop it before installing the new one so
        # the registry never accumulates stale closures.
        if _warm_profile_graph_listener is not None:
            try:
                from .memory.graph import unregister_graph_mutation_listener
                unregister_graph_mutation_listener(_warm_profile_graph_listener)
            except Exception:
                pass
        register_graph_mutation_listener(_invalidate_wp_on_graph_mutation)
        _warm_profile_graph_listener = _invalidate_wp_on_graph_mutation
    except Exception as exc:
        debug_log(
            f"warm profile mutation listener wiring failed (non-fatal): {exc}",
            "memory",
        )

    # Bootstrap missing graph branches and preserve all saved content.
    try:
        from .memory.graph import GraphMemoryStore
        with contextlib.closing(GraphMemoryStore(cfg.db_path)) as graph_store:
            if graph_store.has_unclassified_root_content():
                debug_log("knowledge graph contains unclassified root content; preserving saved memory", "memory")
                print("🧠 Saved memory includes unclassified notes. All saved knowledge is preserved.", flush=True)
                print("   📂 Review root-level notes in the Memory Viewer.", flush=True)
    except Exception as e:
        debug_log(f"graph startup inspection failed (non-fatal): {e}", "memory")

    # Check location detection status
    if cfg.location_enabled and not is_location_available():
        print("⚠️ 📍 Optional location features unavailable. Add a GeoLite2 database in Setup → Location.", flush=True)
    elif cfg.location_enabled:
        location_context = get_location_context(
            config_ip=cfg.location_ip_address,
            auto_detect=cfg.location_auto_detect,
            resolve_cgnat_public_ip=cfg.location_cgnat_resolve_public_ip,
            location_cache_minutes=cfg.location_cache_minutes,
        )
        if location_context == "Location: Unknown":
            print("📍 Location detection not available", flush=True)
            if not is_location_available():
                print("     GeoLite2 database not found. Download from:", flush=True)
                print("     https://www.maxmind.com/en/geolite2/signup", flush=True)
            else:
                print("     Could not detect public IP address.", flush=True)
                print("     Configure 'location_ip_address' in config.json", flush=True)
                print("     or run the setup wizard to configure location.", flush=True)
        else:
            print(f"📍 {location_context}", flush=True)
    else:
        print("📍 Location services disabled", flush=True)

    # Initialize TTS
    print(f"🔊 Initializing TTS engine ({cfg.tts_engine})...", flush=True)
    tts = create_tts_engine(
        engine=cfg.tts_engine,
        enabled=cfg.tts_enabled,
        voice=cfg.tts_voice,
        rate=cfg.tts_rate,
        # Chatterbox parameters
        device=cfg.tts_chatterbox_device,
        audio_prompt_path=cfg.tts_chatterbox_audio_prompt,
        exaggeration=cfg.tts_chatterbox_exaggeration,
        cfg_weight=cfg.tts_chatterbox_cfg_weight,
        # Piper parameters
        piper_model_path=cfg.tts_piper_model_path,
        piper_speaker=cfg.tts_piper_speaker,
        piper_length_scale=cfg.tts_piper_length_scale,
        piper_noise_scale=cfg.tts_piper_noise_scale,
        piper_noise_w=cfg.tts_piper_noise_w,
        piper_sentence_silence=cfg.tts_piper_sentence_silence,
        # Home Assistant parameters
        home_assistant_url=getattr(
            cfg, "tts_home_assistant_url",
            "http://192.168.178.105:8123",
        ),
        home_assistant_entity_id=getattr(
            cfg, "tts_home_assistant_entity_id",
            "tts.zubairs_zimmer_pico_tts_de_de",
        ),
        home_assistant_token_file=getattr(
            cfg, "tts_home_assistant_token_file",
            "~/.config/jarvis/ha_token",
        ),
    )
    _global_tts_engine = tts  # Expose for face widget speaking animation
    _start_tts_engine(tts)

    _global_task_manager = _create_task_service(db, cfg, _global_dialogue_memory)
    if _global_task_manager is not None:
        print("📋 Task service ready", flush=True)

    # --- OpenRGB RGB integration (must init before TTS audio callbacks) ---
    _global_rgb_manager = None
    _rgb_audio_visualizer = None
    _openrgb_server_manager = None
    try:
        from jarvis.core_themes import core_hex, resolve_core_theme

        rgb_enabled = bool(getattr(cfg, "rgb_enabled", False))
        if rgb_enabled:
            from jarvis.rgb.openrgb_lifecycle import OpenRGBServerManager

            # Default to the two target devices when no fragments are set.
            # The GUI/advanced config can override this with name fragments.
            device_fragments = list(getattr(cfg, "rgb_devices", []) or [])
            if not device_fragments:
                device_fragments = ["HyperX", "ROCCAT"]

            theme_name = resolve_core_theme(
                getattr(cfg, "ui_core_theme", None)
                or getattr(cfg, "core_theme", None)
                or getattr(cfg, "ai_core_theme", None)
            )
            base_color = core_hex(theme_name)

            # Wait for an existing or newly started OpenRGB server before
            # creating the SDK manager. The wait is bounded and never blocks
            # the GUI thread: the daemon runs outside the Qt event loop.
            _openrgb_server_manager = OpenRGBServerManager(
                host=getattr(cfg, "rgb_host", "127.0.0.1"),
                port=int(getattr(cfg, "rgb_port", 6742)),
            )
            server_status = _openrgb_server_manager.ensure_running()
            if not server_status.ready:
                _global_rgb_manager = None
                _rgb_audio_visualizer = None
                _write_rgb_unavailable_status(server_status.message, base_color)
                print(
                    f"  ⚠️ OpenRGB server unavailable: {server_status.message}",
                    flush=True,
                )
                debug_log(
                    f"OpenRGB server unavailable: {server_status.message}",
                    "rgb",
                )
            elif not _start_rgb_components(cfg, theme_name, base_color):
                # _start_rgb_components wrote the error status.
                pass
        else:
            _global_rgb_manager = None
            _rgb_audio_visualizer = None
            _openrgb_server_manager = None
            _write_rgb_disabled_status("RGB disabled")
            debug_log("OpenRGB RGB integration disabled", "rgb")
    except Exception as exc:
        _global_rgb_manager = None
        _rgb_audio_visualizer = None
        _write_rgb_unavailable_status(f"RGB init failed: {exc}")
        print(f"  ⚠️ OpenRGB RGB unavailable: {type(exc).__name__}: {exc}", flush=True)
        debug_log(f"OpenRGB RGB init failed: {exc}", "rgb")

    # --- OpenRGB TTS audio integration (after RGB init) ---
    if _rgb_audio_visualizer is not None and _global_rgb_manager is not None:
        _install_rgb_tts_callbacks()

    if getattr(cfg, "rgb_test_mode", False) and _global_rgb_manager is not None:
        def _run_rgb_self_test():
            time.sleep(2.0)
            if _global_rgb_manager is not None:
                _global_rgb_manager.test_effect(JarvisRGBState.LISTENING)

        threading.Thread(target=_run_rgb_self_test, daemon=True).start()

    # Initialize voice listening (only if dependencies available)
    print("🎤 Preparing speech recognition in the background...", flush=True)
    _global_stt_manager = STTManager(cfg)
    voice_thread: Optional[threading.Thread] = None
    voice_thread = VoiceListener(
        db, cfg, tts, _global_dialogue_memory,
        stt_manager=_global_stt_manager,
    )
    voice_thread.start()
    _global_voice_listener = voice_thread
    _create_ptt_engine(voice_thread)
    if _global_ptt_engine is None:
        reason = _last_ptt_init_error
        if reason is None:
            reason = "STTManager/config not available"
        print(f"  ⚠️ PTT engine unavailable: {type(reason).__name__}: {reason}", flush=True)
        print("  ⚠️ PTT requests will be rejected", flush=True)
    else:
        print("  🟢 PTT engine ready", flush=True)

    # Initialize dictation engine (hold-to-dictate). In exclusive PTT mode
    # dictation must not open a competing microphone stream or hotkey.
    dictation = None
    _ptt_mode = str(getattr(cfg, "voice_control_mode", "wake_word") or "wake_word").lower()
    _ptt_mode = "push_to_talk" if _ptt_mode in ("ptt", "push_to_talk", "push-to-talk") else "wake_word"
    if bool(getattr(cfg, "dictation_enabled", True)) and _ptt_mode != "push_to_talk":
        try:
            from .dictation.dictation_engine import DictationEngine as _DE  # noqa: F811

            def _on_dictation_start():
                voice_thread.set_capture_paused('dictation', True)
                try:
                    from jarvis.activity import JarvisState, get_jarvis_state
                    get_jarvis_state().set_state(JarvisState.DICTATING)
                except Exception:
                    pass
                debug_log("dictation started — listener paused", "dictation")

            def _on_dictation_processing_start():
                try:
                    from jarvis.activity import JarvisState, get_jarvis_state
                    get_jarvis_state().set_state(JarvisState.DICTATION_PROCESSING)
                except Exception:
                    pass
                debug_log("dictation processing started — transcribing captured audio", "dictation")

            def _on_dictation_end():
                voice_thread.set_capture_paused('dictation', False)
                try:
                    from jarvis.activity import JarvisState, get_jarvis_state
                    get_jarvis_state().set_state(JarvisState.IDLE)
                except Exception:
                    pass
                debug_log("dictation ended — listener resumed", "dictation")

            dictation = _DE(
                whisper_model_ref=lambda: voice_thread.model,
                whisper_backend_ref=lambda: voice_thread._whisper_backend,
                mlx_repo_ref=lambda: voice_thread._mlx_model_repo,
                hotkey=cfg.dictation_hotkey,
                sample_rate=int(getattr(cfg, "sample_rate", 16000)),
                on_dictation_start=_on_dictation_start,
                on_dictation_processing_start=_on_dictation_processing_start,
                on_dictation_end=_on_dictation_end,
                transcribe_lock=voice_thread.transcribe_lock,
                voice_device=getattr(cfg, "voice_device", None),
                filler_removal=getattr(cfg, "dictation_filler_removal", False),
                custom_dictionary=getattr(cfg, "dictation_custom_dictionary", []),
                cfg=cfg,
                chat_model=cfg.llm_chat_model,
                thinking=getattr(cfg, "dictation_thinking_enabled", False),
            )
            dictation.start()
            _global_dictation_engine = dictation
            if dictation._started:
                from jarvis.dictation.dictation_engine import format_hotkey_display
                hotkey_display = format_hotkey_display(cfg.dictation_hotkey)
                print(f"🎙️ Dictation enabled (hold {hotkey_display} to dictate)", flush=True)
        except Exception as e:
            debug_log(f"dictation engine init failed: {e}", "dictation")
            print(f"  ⚠ Dictation not available: {e}", flush=True)
    elif _ptt_mode == "push_to_talk":
        print("🎙️ Dictation disabled in exclusive PTT mode", flush=True)
    else:
        print("🎙️ Dictation disabled", flush=True)

    if smoke_test:
        request_stop()
        timer_manager.shutdown(timeout_sec=0)
        print("SMOKE_TEST_INIT_OK", flush=True)
        debug_log("smoke test: all components initialised successfully", "jarvis")

        # Clean shutdown: stop RGB and audio visualizer first, then engines.
        _stop_rgb_stack()

        # Clean shutdown: stop engines, close database, tear down MCP runtime.
        # The caller is responsible for printing SMOKE_TEST_PASSED / FAILED.
        if dictation is not None:
            try:
                dictation.stop()
            except Exception:
                pass

        if voice_thread is not None:
            try:
                voice_thread.stop()
                voice_thread.join(timeout=2.0)
            except Exception:
                pass

        if _global_task_manager is not None:
            _global_task_manager.shutdown(wait=True)
            _global_task_manager = None

        with query_lock():
            timer_manager.shutdown(timeout_sec=None)
            if tts is not None:
                try:
                    tts.stop()
                except Exception:
                    pass

            try:
                from .tools.external.mcp_runtime import shutdown_runtime
                shutdown_runtime()
            except Exception:
                pass

            db.close()

        if _warm_profile_graph_listener is not None:
            try:
                from .memory.graph import unregister_graph_mutation_listener
                unregister_graph_mutation_listener(_warm_profile_graph_listener)
            except Exception:
                pass
            _warm_profile_graph_listener = None

        # Reset module-level globals so in-process re-entry is clean.
        _global_dialogue_memory = None
        _global_tts_engine = None
        _global_dictation_engine = None

        return

    # Periodic diary update checking
    last_diary_check = time.time()
    diary_check_interval = 60.0

    # Start stdin monitor thread.
    # Two jobs:
    #   1. Windows shutdown signal: CTRL_BREAK_EVENT doesn't work reliably with
    #      CREATE_NO_WINDOW, so we treat stdin EOF / a bare "SHUTDOWN" line as a
    #      stop request (unchanged behaviour).
    #   2. Subprocess chat query-in: the desktop app writes
    #      ``__CHAT_QUERY__:{"text":"..."}`` lines so the chat window can submit
    #      text when the daemon runs as a separate process. Non-chat lines are
    #      ignored so the monitor is a no-op for users who never open the chat.
    def stdin_monitor():
        try:
            # When parent closes our stdin, readline returns empty
            while True:
                line = sys.stdin.readline()
                if not line:  # EOF - stdin closed
                    debug_log("stdin closed, requesting stop", "jarvis")
                    request_stop()
                    break
                stripped = line.strip()
                if stripped == "SHUTDOWN":
                    debug_log("SHUTDOWN command received, requesting stop", "jarvis")
                    request_stop()
                    break
                if handle_task_stdin_line(stripped):
                    continue
                # Chat query-in (subprocess mode). Returns False for any other
                # line, which we silently ignore.
                if handle_voice_pause_stdin_line(stripped):
                    continue
                if handle_ptt_press_stdin_line(stripped):
                    continue
                if handle_ptt_release_stdin_line(stripped):
                    continue
                if handle_ptt_confirm_stdin_line(stripped):
                    continue
                if handle_ptt_mode_stdin_line(stripped):
                    continue
                if handle_rgb_color_stdin_line(stripped):
                    continue
                if handle_rgb_status_stdin_line(stripped):
                    continue
                if handle_rgb_test_color_stdin_line(stripped):
                    continue
                if handle_rgb_reconnect_stdin_line(stripped):
                    continue
                if handle_chat_cancel_stdin_line(stripped):
                    continue
                if handle_chat_new_session_stdin_line(stripped):
                    continue
                if handle_chat_rewind_stdin_line(stripped):
                    continue
                if handle_chat_restore_stdin_line(stripped):
                    continue
                if stripped.startswith(CHAT_QUERY_IPC_PREFIX):
                    handle_chat_query_stdin_line(stripped)
        except Exception:
            pass  # stdin might not be available

    # Run the monitor on Windows (shutdown signal) and whenever the desktop
    # app explicitly signals it owns our stdin (subprocess chat query-in on
    # any platform). The desktop app sets JARVIS_STDIN_IPC=1 when spawning us
    # so that a bare ``python -m jarvis.main < /dev/null`` (or a systemd unit
    # with StandardInput=null) does NOT start the monitor and immediately exit
    # on EOF. Bundled mode uses a QThread, not a subprocess, so it's skipped.
    _start_stdin_monitor = (
        (sys.platform == "win32" and not getattr(sys, 'frozen', False))
        or (
            not getattr(sys, 'frozen', False)
            and os.environ.get("JARVIS_STDIN_IPC") == "1"
        )
    )
    if _start_stdin_monitor:
        stdin_thread = threading.Thread(target=stdin_monitor, daemon=True)
        stdin_thread.start()

    try:
        # Main daemon loop
        while not _global_stop_requested:
            time.sleep(1.0)
            now = time.time()

            # Periodically check if diary should be updated
            if now - last_diary_check >= diary_check_interval:
                _check_and_update_diary(db, cfg, verbose=False)
                last_diary_check = now

        # Keep voice thread alive (unless stop requested)
        if voice_thread is not None:
            while voice_thread.is_alive() and not _global_stop_requested:
                time.sleep(0.5)
                _check_and_update_diary(db, cfg, verbose=False)

    except KeyboardInterrupt:
        debug_log("daemon received KeyboardInterrupt", "jarvis")
    finally:
        request_stop()
        timer_manager.shutdown(timeout_sec=0)
        print("🔄 Daemon shutting down - saving memory...", flush=True)
        debug_log("daemon finally block starting - performing cleanup", "jarvis")

        # Clean shutdown - stop RGB and audio visualizer first (before
        # engines that might change state), then dictation, voice, etc.
        _stop_rgb_stack()

        # Clean shutdown - stop dictation first
        if dictation is not None:
            debug_log("stopping dictation engine...", "jarvis")
            dictation.stop()
            debug_log("dictation engine stopped", "jarvis")

        if voice_thread is not None:
            debug_log("stopping voice thread...", "jarvis")
            voice_thread.stop()
            try:
                voice_thread.join(timeout=2.0)
            except Exception:
                pass
            debug_log("voice thread stopped", "jarvis")

        if _global_task_manager is not None:
            _global_task_manager.shutdown(wait=True)
            _global_task_manager = None

        # The grace-period warning does not retire a live query's resources.
        # Final cleanup acquires their shared owner lock before saving or closing.
        wait_for_chat_worker(timeout_sec=5.0)

        with query_lock():
            timer_manager.shutdown(timeout_sec=None)
            # Final diary update before shutdown
            debug_log("performing final diary update (force=True)...", "jarvis")
            print("📝 Updating diary before shutdown...", flush=True)

            # Check dialogue memory status
            if _global_dialogue_memory is None:
                print("⚠️ Dialogue memory is None - nothing to save", flush=True)
            else:
                # Display-only count; actual save uses the atomic snapshot path.
                pending = _global_dialogue_memory.get_pending_chunks()
                print(f"💬 Found {len(pending)} pending conversation chunks", flush=True)

            # Use callbacks if they were set by desktop app (for live UI updates in bundled mode)
            # Use IPC (stdout events) if callbacks not set (subprocess mode)
            use_callbacks = any(_diary_update_callbacks.values())
            use_ipc = not use_callbacks  # Subprocess mode - emit events to stdout
            _check_and_update_diary(db, cfg, verbose=True, force=True, timeout_sec=SHUTDOWN_DIARY_TIMEOUT_SEC, use_callbacks=use_callbacks, use_ipc=use_ipc)
            print("✅ Diary update complete", flush=True)
            debug_log("diary update complete", "jarvis")

            if tts is not None:
                tts.stop()

            # Tear down persistent MCP sessions after task workers have stopped.
            try:
                from .tools.external.mcp_runtime import shutdown_runtime
                shutdown_runtime()
            except Exception as _e:
                debug_log(f"MCP runtime shutdown error: {_e}", "jarvis")

            db.close()

        # Drop the warm-profile graph listener so the module registry does
        # not retain a closure pointing at this run's DialogueMemory after
        # shutdown — relevant for tests and any embedder that re-runs the
        # daemon in-process.
        if _warm_profile_graph_listener is not None:
            try:
                from .memory.graph import unregister_graph_mutation_listener
                unregister_graph_mutation_listener(_warm_profile_graph_listener)
            except Exception:
                pass
            _warm_profile_graph_listener = None

        debug_log("daemon stopped", "jarvis")
        print("👋 Daemon stopped", flush=True)


if __name__ == "__main__":
    import sys as _sys
    smoke_test = "--smoke-test" in set(_sys.argv[1:])
    main(smoke_test=smoke_test)
