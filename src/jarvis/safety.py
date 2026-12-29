"""Central action safety for Jarvis tools.

The safety gate is deliberately independent of the language model.  A model
may propose a tool call, but the execution layer decides whether that call is
allowed.  Critical actions require a short-lived, single-use confirmation that
is bound to the exact tool name and argument object.

Safety rules:
- Risk 1 (read-only) and risk 2 (normal) execute without a confirmation.
- Risk 3 (critical) requires an explicit, in-turn user confirmation.
- Only one critical action can be pending at a time.  A new user request
  clears the pending action before the next model turn.
- Expired confirmations are discarded and can never be reused.
- MCP/external tools default to critical because their behaviour is not known
  to the built-in risk metadata.
"""

from __future__ import annotations

import json
import re
import secrets
import time
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Callable, Optional

from .debug import debug_log


def _log_safety(event: str, tool_name: Optional[str] = None) -> None:
    suffix = f" for {tool_name}" if tool_name else ""
    debug_log(f"safety: {event}{suffix}", "safety")


class RiskLevel(IntEnum):
    READ_ONLY = 1
    NORMAL = 2
    CRITICAL = 3


@dataclass(frozen=True)
class PendingAction:
    """A critical tool call awaiting an explicit user confirmation."""

    tool_name: str
    arguments: dict[str, Any]
    token: str
    created_at: float
    expires_at: float

    def is_expired(self, now: Optional[float] = None) -> bool:
        current = time.monotonic() if now is None else now
        return current >= self.expires_at


@dataclass(frozen=True)
class TurnResolution:
    """Result of classifying the latest user turn against a pending action."""

    status: str  # none, confirmed, declined, expired, clarify
    pending: Optional[PendingAction] = None
    message: Optional[str] = None


@dataclass(frozen=True)
class ToolDecision:
    """Result of checking one proposed tool call."""

    status: str  # allowed, confirm_required, confirm_pending, expired, mismatch
    action: Optional[PendingAction] = None
    message: Optional[str] = None


_POSITIVE_EXACT = {
    "ja",
    "jawohl",
    "jo",
    "okay",
    "ok",
    "einverstanden",
    "bestätige",
    "bestätigen",
    "bestätigt",
    "mach",
    "mach das",
    "mach den vorgang",
    "mach die aktion",
    "do it",
    "do",
    "yes",
    "yeah",
    "yep",
    "confirm",
    "confirmed",
}

_NEGATIVE_EXACT = {
    "nein",
    "nee",
    "nee danke",
    "nein danke",
    "kein",
    "nicht",
    "abbrechen",
    "abbruch",
    "stopp",
    "verweigere",
    "verweigern",
    "do not",
    "no",
    "cancel",
    "cancelled",
}

_POSITIVE_AFTER_AFFIRMATIVE = {
    "mach",
    "mach das",
    "mach den vorgang",
    "mach die aktion",
    "do",
    "do it",
    "yes",
    "confirm",
    "confirmed",
}

_TRAILING_FILLER = {"bitte", "gerne"}


def _normalize_confirmation(text: str) -> str:
    value = (text or "").strip().lower()
    value = re.sub(r"[.!?]+$", "", value)
    value = re.sub(r"[\s,;:]+", " ", value).strip()
    return value


def _is_confirmation(text: str) -> bool:
    """Return True only for an unambiguous, standalone confirmation.

    Longer utterances (for example "ja, und schalt das Licht aus") are not
    treated as confirmations.  They clear any pending action and are handled
    as new requests, which prevents a confirmation from silently authorizing
    a different, unconfirmed action.
    """
    value = _normalize_confirmation(text)
    if not value:
        return False
    tokens = value.split()
    while tokens and tokens[-1] in _TRAILING_FILLER:
        tokens.pop()
    value = " ".join(tokens)
    if value in _POSITIVE_EXACT:
        return True
    # Accept "ja mach das", "okay, mach den Vorgang", etc.
    for prefix in ("ja", "jawohl", "jo", "okay", "ok"):
        if value.startswith(prefix + " "):
            remainder = value[len(prefix) + 1 :]
            if remainder in _POSITIVE_AFTER_AFFIRMATIVE:
                return True
    return False


def _is_decline(text: str) -> bool:
    """Return True only for an unambiguous standalone refusal.

    A refusal with additional content is handled as a new request instead, so
    "nein, mach stattdessen X" can still do X after clearing the old pending
    action.
    """
    value = _normalize_confirmation(text)
    if not value:
        return False
    tokens = value.split()
    while tokens and tokens[-1] in _TRAILING_FILLER:
        tokens.pop()
    return " ".join(tokens) in _NEGATIVE_EXACT


def _canonical_json(value: Any) -> str:
    """Stable JSON used for binding a confirmation to exact arguments."""
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
    except Exception:
        return repr(value)


def describe_action(tool_name: str, arguments: Optional[dict[str, Any]]) -> str:
    """Build a short, user-facing description of a proposed action."""
    args = arguments if isinstance(arguments, dict) else {}
    operation = str(args.get("operation") or "").strip().lower()
    path = args.get("path")
    path_text = f" '{path}'" if isinstance(path, str) and path else ""

    if tool_name == "localFiles":
        if operation == "delete":
            return f"Datei oder Verzeichnis{path_text} löschen"
        if operation == "write":
            return f"Datei{path_text} beschreiben"
        if operation == "append":
            return f"Datei{path_text} ergänzen"
        if operation == "read":
            return f"Datei{path_text} lesen"
        return f"localFiles-{operation or 'unbekannte Operation'} ausführen"

    if tool_name == "deleteMeal":
        meal_id = args.get("id")
        if meal_id is not None:
            return f"Essens-Eintrag ID {meal_id} löschen"
        return "Essens-Eintrag löschen"

    if "__" in tool_name:
        server, tool = tool_name.split("__", 1)
        return f"MCP-Tool {tool} auf Server {server} ausführen"

    return f"Tool {tool_name} ausführen"


def _confirmation_required_message(action: PendingAction) -> str:
    return (
        f"Bestätigung erforderlich: "
        f"{describe_action(action.tool_name, action.arguments)}. "
        "Führe die Aktion erst aus, wenn der Nutzer ausdrücklich zustimmt. "
        "Frage nach der Bestätigung und warte auf die Antwort."
    )


class SafetySession:
    """Per-conversation pending critical action and confirmation state."""

    def __init__(
        self,
        timeout_sec: float = 120.0,
        clock: Optional[Callable[[], float]] = None,
    ):
        self.timeout_sec = float(timeout_sec)
        self._clock = clock or time.monotonic
        self._pending: Optional[PendingAction] = None

    @property
    def pending(self) -> Optional[PendingAction]:
        """Return the pending action, discarding it once it has expired."""
        if self._pending is not None and self._pending.is_expired(self._clock()):
            self._pending = None
        return self._pending

    def clear_pending(self) -> None:
        """Drop any pending action without executing it."""
        self._pending = None

    def reserve(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> tuple[bool, str, Optional[PendingAction]]:
        """Reserve a critical action for confirmation.

        Returns ``(True, "reserved", action)`` when a new pending action was
        created, or ``(False, status, None)`` when one is already pending or
        the action could not be reserved.
        """
        now = self._clock()
        if self._pending is not None:
            if self._pending.is_expired(now):
                self._pending = None
            else:
                return False, "pending", None
        action = PendingAction(
            tool_name=tool_name,
            arguments=dict(arguments or {}),
            token=secrets.token_urlsafe(24),
            created_at=now,
            expires_at=now + self.timeout_sec,
        )
        self._pending = action
        _log_safety("confirmation required", tool_name)
        return True, "reserved", action

    def check_tool(
        self,
        tool_name: str,
        arguments: Optional[dict[str, Any]],
        risk_level: RiskLevel,
        confirmation_token: Optional[str] = None,
    ) -> ToolDecision:
        """Check a proposed tool call against the pending action.

        Non-critical calls execute immediately.  Critical calls either consume
        a valid, bound confirmation or create a pending action and ask the
        caller to obtain explicit user confirmation.
        """
        now = self._clock()
        expired_action = None
        if self._pending is not None and self._pending.is_expired(now):
            expired_action = self._pending
            self._pending = None

        if expired_action is not None and confirmation_token:
            _log_safety("confirmation expired", tool_name)
            return ToolDecision(
                "expired",
                None,
                "Die Bestätigung ist abgelaufen. Bitte stell die Anfrage erneut "
                "und bestätige sie erneut.",
            )

        if self._pending is not None:
            if not confirmation_token:
                _log_safety("confirmation pending", tool_name)
                return ToolDecision(
                    "confirm_pending",
                    self._pending,
                    "Es steht bereits eine Bestätigung ausstehend. "
                    "Beantworte sie zuerst, bevor ein anderer "
                    "Werkzeugaufruf ausgeführt wird.",
                )
            if not secrets.compare_digest(self._pending.token, confirmation_token):
                _log_safety("confirmation token mismatch", tool_name)
                return ToolDecision(
                    "mismatch",
                    None,
                    "Die Bestätigung gehört nicht zu diesem Werkzeugaufruf. "
                    "Keine Aktion ausgeführt.",
                )
            if (
                self._pending.tool_name != tool_name
                or _canonical_json(self._pending.arguments)
                != _canonical_json(arguments or {})
            ):
                _log_safety("confirmation argument mismatch", tool_name)
                return ToolDecision(
                    "mismatch",
                    None,
                    "Die Bestätigung passt nicht zu den übergebenen "
                    "Werkzeugparametern. Keine Aktion ausgeführt.",
                )
            action = self._pending
            self._pending = None
            _log_safety("confirmation consumed", tool_name)
            return ToolDecision("allowed", action, None)

        if risk_level < RiskLevel.CRITICAL:
            return ToolDecision("allowed", None, None)

        ok, status, action = self.reserve(tool_name, arguments or {})
        if not ok or action is None:
            return ToolDecision(
                "confirm_pending",
                self._pending,
                "Es steht bereits eine Bestätigung ausstehend.",
            )
        _log_safety("confirmation required", tool_name)
        return ToolDecision(
            "confirm_required",
            action,
            _confirmation_required_message(action),
        )

    def handle_turn(self, text: str) -> TurnResolution:
        """Classify the user's latest turn relative to a pending action.

        A non-confirmation, non-decline clears the pending action because it is
        a new request.  This is intentionally conservative: stale confirmations
        must not survive an unrelated turn.
        """
        if self._pending is None:
            return TurnResolution("none")

        now = self._clock()
        if self._pending.is_expired(now):
            self._pending = None
            _log_safety("confirmation expired", None)
            return TurnResolution(
                "expired",
                message=(
                    "Die Bestätigung ist abgelaufen. Bitte stell die Anfrage erneut "
                    "und bestätige sie erneut."
                ),
            )

        if _is_decline(text):
            action = self._pending
            self._pending = None
            _log_safety("confirmation declined", action.tool_name)
            return TurnResolution("declined", action)

        if _is_confirmation(text):
            # Keep the pending action until the execution layer consumes the
            # token.  Clearing it here would make the follow-up tool call look
            # like an unconfirmed new critical action.
            _log_safety("confirmation received", self._pending.tool_name)
            return TurnResolution("confirmed", self._pending)

        # Anything else is a new request and must not inherit the old action.
        self._pending = None
        _log_safety("pending cleared by new request", None)
        return TurnResolution("none")


def get_safety_session(dialogue_memory: Any) -> SafetySession:
    """Return the conversation's safety session, creating it on first use."""
    session = getattr(dialogue_memory, "_jarvis_safety_session", None)
    if isinstance(session, SafetySession):
        return session
    session = SafetySession()
    try:
        setattr(dialogue_memory, "_jarvis_safety_session", session)
    except Exception:
        # Fall back to a per-call session.  The caller still gets enforcement;
        # persistence across turns is only possible when the dialogue object
        # accepts the attribute.
        pass
    return session