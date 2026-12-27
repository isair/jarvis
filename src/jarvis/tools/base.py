"""Base tool interface for Jarvis tools.

This module defines the common interface that all tools must implement,
ensuring consistency with MCP tool format and enabling dictionary-based execution.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Callable
from ..safety import RiskLevel
from .types import ToolExecutionResult


class ToolContext:
    """Context object containing all the resources a tool might need."""

    def __init__(
        self,
        db,
        cfg,
        system_prompt: str,
        original_prompt: str,
        redacted_text: str,
        max_retries: int,
        user_print: Callable[[str], None],
        language: Optional[str] = None,
        transcript_context: str = "",
        cancel_event=None,
        skill_session=None,
    ):
        self.db = db
        self.cfg = cfg
        self.system_prompt = system_prompt
        self.original_prompt = original_prompt
        self.redacted_text = redacted_text
        self.max_retries = max_retries
        self.user_print = user_print
        # ISO-639-1 code of the language Whisper auto-detected for the current
        # utterance (e.g. "en", "tr", "de"). None when the tool is invoked
        # outside the voice path (evals, unit tests, text entry) — tools must
        # treat absence as "no signal" and fall back to their own default
        # rather than assuming English.
        self.language = language
        self.transcript_context = transcript_context
        self.cancel_event = cancel_event
        self.skill_session = skill_session


class Tool(ABC):
    """Base class for all Jarvis tools.

    This interface matches the MCP tool format with name, description, and inputSchema
        properties, while providing a simple execution interface focused on tool logic.

        Implementation guideline:
        - Put all operational logic directly in the `run` method.
        - Keep helper functions module-level only when they provide clear reuse (e.g. nutrition
            extraction helpers used by multiple code paths / tests). Otherwise inline.
        - `run` receives validated args (per schema) and a `ToolContext` giving access to db, cfg,
            prompts, redacted_text, retry allowance, and a user_print callable.
    """

    # Built-in tools default to normal.  Tools with destructive or
    # externally unknown side effects override risk_for(); MCP/external tools
    # are treated as critical by the registry unless explicitly proven safe.
    risk_level = RiskLevel.NORMAL

    def risk_for(self, args: Optional[Dict[str, Any]]) -> RiskLevel:
        """Return the risk level for a concrete argument set."""
        return self.risk_level

    def prepare_generation_schema(self, schema: dict) -> dict:
        """Prepare an owned model-facing copy, preserving the public input contract."""
        return schema

    def retry_arguments(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Arguments identifying the effect when a model retries a call."""
        return args

    def bind_retry_identity(self, current: dict, previous: dict) -> Optional[dict]:
        """Bind non-identical identities when they describe the same prior effect."""
        return None

    def allows_repeated_action(self, args: Dict[str, Any]) -> bool:
        """Whether distinct matching calls in one batch are separate actions.

        Later model turns still use whole-request retry protection.
        """
        return False

    @property
    @abstractmethod
    def name(self) -> str:
        """The canonical tool identifier (camelCase)."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description of what the tool does."""
        pass

    @property
    @abstractmethod
    def inputSchema(self) -> Dict[str, Any]:
        """JSON Schema for tool arguments (matches MCP format)."""
        pass

    @abstractmethod
    def run(self, args: Optional[Dict[str, Any]], context: ToolContext) -> ToolExecutionResult:
        """Execute the tool with the given arguments and context.

        This is the only method tools need to implement. All common concerns
        like user printing, database access, config, etc. are provided via context.

        Args:
            args: Dictionary containing tool arguments (validated against inputSchema)
            context: ToolContext with db, cfg, user_print, etc.

        Returns:
            ToolExecutionResult with execution results
        """
        pass

    def execute(
        self,
        db,
        cfg,
        tool_args: Optional[Dict[str, Any]],
        system_prompt: str,
        original_prompt: str,
        redacted_text: str,
        max_retries: int,
        user_print: Callable[[str], None],
        language: Optional[str] = None,
        transcript_context: str = "",
        cancel_event=None,
        skill_session=None,
    ) -> ToolExecutionResult:
        """Execute the tool (internal method used by registry).

        This method creates the context and calls the tool's run method.
        Tools should implement run(), not this method.
        """
        context = ToolContext(
            db=db,
            cfg=cfg,
            system_prompt=system_prompt,
            original_prompt=original_prompt,
            redacted_text=redacted_text,
            max_retries=max_retries,
            user_print=user_print,
            language=language,
            transcript_context=transcript_context,
            cancel_event=cancel_event,
            skill_session=skill_session,
        )
        return self.run(tool_args, context)
