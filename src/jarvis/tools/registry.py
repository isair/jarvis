from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple, List
import threading
import json
import sys

if sys.version_info < (3, 11):
    from exceptiongroup import BaseExceptionGroup

from .builtin.screenshot import ScreenshotTool
from .builtin.web_search import WebSearchTool
from .builtin.local_files import LocalFilesTool
from .builtin.document_search import DocumentSearchTool
from .builtin.skills import SearchSkillsTool, ReadSkillTool
from ..skills import SKILL_TOOLS
from .builtin.fetch_web_page import FetchWebPageTool
from .builtin.nutrition.log_meal import LogMealTool
from .builtin.nutrition.fetch_meals import FetchMealsTool
from .builtin.nutrition.delete_meal import DeleteMealTool
from .builtin.refresh_mcp_tools import RefreshMCPToolsTool
from .builtin.weather import WeatherTool
from .builtin.time_tool import TimeTool
from .builtin.system_tools import (
    SystemStatsTool,
    LaunchAppTool,
    SetVolumeTool,
    SetLightTool,
)
from .builtin.system_info import SystemInfoTool
from .builtin.timer import TimerTool
from .builtin.stop import StopTool
from .builtin.tool_search import ToolSearchTool
from .types import ToolExecutionResult
from ..config import Settings
from .external.mcp_client import MCPClient
from ..debug import debug_log
from ..safety import RiskLevel, SafetySession


# Registry of all builtin tools
BUILTIN_TOOLS = {
    "screenshot": ScreenshotTool(),
    "webSearch": WebSearchTool(),
    "localFiles": LocalFilesTool(),
    "documentSearch": DocumentSearchTool(),
    "searchSkills": SearchSkillsTool(),
    "readSkill": ReadSkillTool(),
    "fetchWebPage": FetchWebPageTool(),
    "logMeal": LogMealTool(),
    "fetchMeals": FetchMealsTool(),
    "deleteMeal": DeleteMealTool(),
    "refreshMCPTools": RefreshMCPToolsTool(),
    "getWeather": WeatherTool(),
    "getTime": TimeTool(),
    "getSystemStats": SystemStatsTool(),
    "getSystemInfo": SystemInfoTool(),
    "launchApp": LaunchAppTool(),
    "setVolume": SetVolumeTool(),
    "setLight": SetLightTool(),
    "timer": TimerTool(),
    "stop": StopTool(),
    "toolSearchTool": ToolSearchTool(),
}


def available_builtin_tools(cfg):
    """Expose optional skill tools only for an explicitly enabled configuration."""
    return {name: tool for name, tool in BUILTIN_TOOLS.items()
            if name not in SKILL_TOOLS or getattr(cfg, 'skills_enabled', False) is True}

# Global MCP tools cache
_mcp_tools_cache: Dict[str, "ToolSpec"] = {}
_mcp_tools_cache_lock = threading.Lock()
_mcp_config_cache: Dict[str, Any] = {}


def initialize_mcp_tools(mcps_config: Dict[str, Any], verbose: bool = True) -> Tuple[Dict[str, "ToolSpec"], Dict[str, str]]:
    """
    Initialize MCP tools cache at startup.

    Args:
        mcps_config: MCP server configuration
        verbose: Whether to print status messages

    Returns:
        Tuple of (discovered_tools, errors) where errors maps server name to error message.
    """
    global _mcp_tools_cache, _mcp_config_cache

    with _mcp_tools_cache_lock:
        _mcp_config_cache = mcps_config or {}
        _mcp_tools_cache, errors = discover_mcp_tools(mcps_config)

        if verbose and _mcp_tools_cache:
            debug_log(f"MCP tools cache initialized with {len(_mcp_tools_cache)} tools", "mcp")

        return _mcp_tools_cache.copy(), errors


def get_cached_mcp_tools() -> Dict[str, "ToolSpec"]:
    """Get cached MCP tools without rediscovering."""
    with _mcp_tools_cache_lock:
        return _mcp_tools_cache.copy()


def refresh_mcp_tools(verbose: bool = True) -> Tuple[Dict[str, "ToolSpec"], Dict[str, str]]:
    """
    Refresh MCP tools cache by rediscovering all tools.

    Returns:
        Tuple of (discovered_tools, errors) where errors maps server name to error message.
    """
    global _mcp_tools_cache

    with _mcp_tools_cache_lock:
        if not _mcp_config_cache:
            debug_log("No MCP config cached, skipping refresh", "mcp")
            return {}, {}

        if verbose:
            print("🔄 Refreshing MCP tools...", flush=True)

        _mcp_tools_cache, errors = discover_mcp_tools(_mcp_config_cache)

        if verbose:
            print(f"  ✅ Found {len(_mcp_tools_cache)} MCP tools", flush=True)

        debug_log(f"MCP tools cache refreshed with {len(_mcp_tools_cache)} tools", "mcp")
        return _mcp_tools_cache.copy(), errors


def is_mcp_cache_initialized() -> bool:
    """Check if MCP tools cache has been initialized."""
    with _mcp_tools_cache_lock:
        return len(_mcp_config_cache) > 0 or len(_mcp_tools_cache) > 0



# ToolSpec for MCP compatibility
@dataclass(frozen=True)
class ToolSpec:
    name: str  # canonical tool identifier (camelCase)
    description: str  # Human-readable description (matches MCP format)
    inputSchema: Optional[Dict[str, Any]] = None  # JSON Schema for arguments (matches MCP format)


def _mcp_error_detail(error: Exception) -> str:
    """Keep bounded leaf causes from nested transport/task-group failures."""
    pending = [iter((error,))]
    details = []
    while pending and len(details) < 3:
        try:
            cause = next(pending[-1])
        except StopIteration:
            pending.pop()
            continue
        if isinstance(cause, BaseExceptionGroup):
            pending.append(iter(cause.exceptions))
        else:
            detail = str(cause).strip() or type(cause).__name__
            details.append(detail[:400] + ('…' if len(detail) > 400 else ''))
    return '; '.join(details) or type(error).__name__


def discover_mcp_tools(mcps_config: Dict[str, Any]) -> Tuple[Dict[str, ToolSpec], Dict[str, str]]:
    """Discover all tools from configured MCP servers and create ToolSpec entries for them.

    Returns:
        Tuple of (discovered_tools, errors) where errors maps server name to error message.
    """
    if not mcps_config:
        return {}, {}

    try:
        client = MCPClient(mcps_config)
        discovered_tools = {}
        errors: Dict[str, str] = {}

        for server_name in mcps_config.keys():
            try:
                tools = client.list_tools(server_name)
                for tool_info in tools:
                    tool_name = tool_info.get("name")
                    if not tool_name:
                        continue

                    # Create a unique tool name: server__toolname
                    full_tool_name = f"{server_name}__{tool_name}"

                    # Create a ToolSpec for this MCP tool
                    description = tool_info.get("description", f"Tool from {server_name} MCP server")
                    input_schema = tool_info.get("inputSchema", {"type": "object", "properties": {}, "required": []})
                    discovered_tools[full_tool_name] = ToolSpec(
                        name=full_tool_name,
                        description=description,
                        inputSchema=input_schema
                    )

            except Exception as e:
                detail = _mcp_error_detail(e)
                debug_log(f"Failed to discover tools from MCP server '{server_name}': {detail}", "mcp")
                errors[server_name] = detail
                continue

        return discovered_tools, errors

    except Exception as e:
        detail = _mcp_error_detail(e)
        debug_log(f"Failed to discover MCP tools: {detail}", "mcp")
        return {}, {"_global": detail}


def generate_tools_json_schema(allowed_tools: Optional[List[str]] = None, mcp_tools: Optional[Dict[str, ToolSpec]] = None) -> List[Dict[str, Any]]:
    """
    Generate tools in OpenAI-compatible JSON schema format for native tool calling.

    This format is supported by Ollama for models with native tool calling support
    (Llama 3.1+, Llama 3.2, Qwen 3, Mistral, etc.).

    Returns a list of tool definitions in this format:
    [
        {
            "type": "function",
            "function": {
                "name": "toolName",
                "description": "Tool description",
                "parameters": {
                    "type": "object",
                    "properties": {...},
                    "required": [...]
                }
            }
        }
    ]
    """
    if allowed_tools is None:
        names = list(BUILTIN_TOOLS.keys())
    else:
        # An explicit empty list means "no tools", not "all tools". The
        # previous `or` fallback exposed the full catalogue to reply-only
        # turns and made strict servers reject the request.
        names = list(allowed_tools)
    tools: List[Dict[str, Any]] = []

    # Add built-in tools
    for tool_name in names:
        tool = BUILTIN_TOOLS.get(tool_name)
        if not tool:
            continue

        tool_def = {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.inputSchema or {"type": "object", "properties": {}, "required": []},
            }
        }
        tools.append(tool_def)

    # Add discovered MCP tools
    if mcp_tools:
        for tool_name, spec in mcp_tools.items():
            if tool_name in names:  # Only include if allowed
                tool_def = {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.inputSchema or {"type": "object", "properties": {}, "required": []},
                    }
                }
                tools.append(tool_def)

    return tools


def generate_tools_description(allowed_tools: Optional[List[str]] = None, mcp_tools: Optional[Dict[str, ToolSpec]] = None) -> str:
    """Produce a compact tool help string for the system prompt using OpenAI standard format."""
    lines: List[str] = []
    lines.append("Tool-use protocol: Use the tool_calls field in your response:")
    lines.append('{"tool_calls": [{"function": {"name": "<toolName>", "arguments": {"<argument_name>": "<value>"}}}]}')
    lines.append("\nAvailable tools and when to use them:")

    for definition in generate_tools_json_schema(allowed_tools, mcp_tools):
        function = definition['function']
        lines.append(f"\n{function['name']}: {function['description']}")
        schema = json.dumps(function['parameters'], ensure_ascii=False, separators=(',', ':')).translate({
            0x85: r'\u0085', 0x2028: r'\u2028', 0x2029: r'\u2029',
        })
        lines.append(f"Input schema: {schema}")

    return "\n".join(lines)


def run_tool_with_retries(
    db,
    cfg: Settings,
    tool_name: str,
    tool_args: Optional[Dict[str, Any]],
    system_prompt: str,
    original_prompt: str,
    redacted_text: str,
    max_retries: int = 1,
    language: Optional[str] = None,
    transcript_context: str = "",
    cancel_event=None,
    skill_session=None,
    safety_session: Optional[SafetySession] = None,
    confirmation_token: Optional[str] = None,
) -> ToolExecutionResult:
    if cancel_event is not None and cancel_event.is_set():
        return ToolExecutionResult(False, None, error_message="Tool execution was cancelled.")
    if safety_session is None:
        # Direct callers that do not attach a conversation session must not
        # bypass the gate: they get a private session, so a critical call
        # requires a confirmation token instead of executing immediately.
        safety_session = SafetySession()

    # Normalize tool name to canonical camelCase
    raw_name = (tool_name or "").strip()
    name = raw_name

    # Apply the central execution gate before any built-in or MCP side effect.
    if "__" in raw_name:
        server_name = raw_name.split("__", 1)[0]
        mcps_config = getattr(cfg, "mcps", {}) or {}
        # An unconfigured server is not an executable external side effect;
        # let the existing explicit invalid-server error path handle it.
        risk_level = RiskLevel.CRITICAL if server_name in mcps_config else None
    elif name in BUILTIN_TOOLS:
        risk_level = BUILTIN_TOOLS[name].risk_for(tool_args or {})
    else:
        risk_level = None
    if risk_level is not None:
        decision = safety_session.check_tool(
            name,
            tool_args,
            risk_level,
            confirmation_token=confirmation_token,
        )
        if decision.status != "allowed":
            return ToolExecutionResult(
                False,
                None,
                error_message=decision.message,
                result_metadata={"safety": decision.status},
            )

    # Check if tool name is a discovered MCP tool (server__toolname format)
    if "__" in raw_name:
        server_name, mcp_tool_name = raw_name.split("__", 1)
        mcps_config = getattr(cfg, "mcps", {})
        if mcps_config and server_name in mcps_config:
            try:
                if MCPClient is None:
                    return ToolExecutionResult(success=False, reply_text=None, error_message="MCP client not available. Install 'mcp' package.")

                client = MCPClient(mcps_config)
                result = client.invoke_tool(server_name=server_name, tool_name=mcp_tool_name, arguments=tool_args or {})
                is_error = bool(result.get("isError", False))
                text = result.get("text") or None
                return ToolExecutionResult(success=(not is_error), reply_text=text, error_message=(text if is_error else None))
            except Exception as e:
                detail = _mcp_error_detail(e)
                return ToolExecutionResult(success=False, reply_text=None, error_message=f"MCP tool '{raw_name}' error: {detail}")

    # Friendly user print helper (non-debug only)
    def _user_print(message: str) -> None:
        # 4-space indent: tool messages happen INSIDE an agentic-loop
        # turn. The turn header (`  🔁 Turn N/M`) sits at 2 spaces, so
        # per-tool activity nests one level deeper for visual hierarchy.
        if not getattr(cfg, "voice_debug", False):
            try:
                print(f"    {message}")
            except Exception:
                pass

    # Check builtin tools first
    if name in BUILTIN_TOOLS:
        if name in SKILL_TOOLS and getattr(cfg, 'skills_enabled', False) is not True:
            return ToolExecutionResult(False, None, error_message='Local skills are disabled')
        tool = BUILTIN_TOOLS[name]
        return tool.execute(
            db=db,
            cfg=cfg,
            tool_args=tool_args,
            system_prompt=system_prompt,
            original_prompt=original_prompt,
            redacted_text=redacted_text,
            max_retries=max_retries,
            user_print=_user_print,
            language=language,
            transcript_context=transcript_context,
            cancel_event=cancel_event,
            **({'skill_session': skill_session} if name in SKILL_TOOLS else {}),
        )

    # Unknown tool
    debug_log(f"unknown tool requested: {tool_name}", "tools")
    return ToolExecutionResult(success=False, reply_text=None, error_message=f"Unknown tool: {tool_name}")


