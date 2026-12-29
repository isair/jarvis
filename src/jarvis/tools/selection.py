"""
Tool selection — pick relevant tools for a user query.

Strategies (ToolSelectionStrategy enum):
  - ALL:       return every tool (no filtering)
  - KEYWORD:   score tools by keyword overlap with the query
  - EMBEDDING: rank tools by cosine similarity of embeddings
  - LLM:       ask a lightweight LLM call to choose tools
"""

from __future__ import annotations

import json
import re
import weakref
from threading import Lock
from enum import Enum
from typing import Dict, List, Optional, TYPE_CHECKING

from ..debug import debug_log
from ..llm import CHAT_CONTEXT_TOKENS, LLMBackend

if TYPE_CHECKING:
    from .base import Tool
    from .registry import ToolSpec


class ToolSelectionStrategy(Enum):
    ALL = "all"
    KEYWORD = "keyword"
    EMBEDDING = "embedding"
    LLM = "llm"


# Tools that must always be available regardless of selection strategy.
_ALWAYS_INCLUDED = {"stop"}

# Minimum number of tools to return from similarity-based strategies.
# Prevents overly aggressive filtering that would leave the model with nothing useful.
_MIN_SELECTED = 3

# Maximum number of tools to return from similarity-based strategies. A high
# cap keeps the prompt small enough that small models (gemma4:e2b) don't drift
# to their training priors under token pressure. When the top-ranked tool is a
# clear winner and the rest are noise, we want 3–5 tools, not 29.
_MAX_SELECTED = 8

# Keyword fallback must not turn an unmatched/vague query into the whole
# catalogue (the old behaviour selected 18+ tools and blew the context).
_MAX_KEYWORD_TOOLS = 8

# Small synonym set for the keyword fallback so a clear request such as
# "what did I eat" still reaches meal tools without exposing the catalogue.
_QUERY_SYNONYMS = {
    "eat": {"meal", "meals", "food"},
    "eating": {"meal", "meals", "food"},
    "food": {"meal", "meals", "eat"},
    "meals": {"meal", "eat"},
    "recipe": {"cook", "cooking", "meal"},
    "cook": {"recipe", "recipes", "meal"},
    "search": {"search"},
    "find": {"search"},
    "google": {"search"},
    "weather": {"forecast"},
    "forecast": {"weather"},
    "time": {"uhrzeit", "date"},
    "date": {"time", "uhrzeit"},
    "light": {"licht", "lights"},
    "lights": {"light", "licht"},
    "volume": {"lautstärke", "lautstaerke", "lauter", "leiser", "ton", "audio", "sound", "stumm"},
    "lautstärke": {"volume", "lautstaerke", "lauter", "leiser", "ton", "audio", "sound", "stumm"},
    "lautstaerke": {"volume", "lautstärke", "lauter", "leiser", "ton", "audio", "sound", "stumm"},
    # Umlaut-folded forms produced by _tokenise.
    "lautstarke": {"volume", "lautstaerke", "lauter", "leiser", "ton", "audio", "sound", "stumm"},
    "lauter": {"volume", "lautstarke", "lautstaerke"},
    "leiser": {"volume", "lautstarke", "lautstaerke"},
    "ton": {"volume", "lautstarke"},
    "audio": {"volume", "lautstarke"},
    "sound": {"volume", "lautstarke"},
    "stumm": {"volume", "lautstarke"},
    "stummschalten": {"volume", "lautstarke"},
    "firefox": {"browser"},
    "browser": {"firefox"},
}

# Relative similarity threshold for embedding strategy.
# A tool is kept when its cosine similarity >= top_score * _RELATIVE_THRESHOLD.
# This adapts to the actual score distribution rather than using a fixed cutoff
# that either passes everything (too low) or nothing (too high).
#
# Set high (0.97) because nomic-embed-text gives a very high baseline
# similarity across all tools (most pairs land in the 0.6–0.8 range regardless
# of semantic overlap). A looser threshold like 0.85 lets nearly every tool
# through, defeating the filter. 0.97 keeps only the tools genuinely close to
# the top match.
_RELATIVE_THRESHOLD = 0.97

# Hard cap on tools returned by the LLM router. Small routing models
# (gemma4:e2b and similar) sometimes echo the entire catalogue; the cap
# guarantees the downstream prompt stays compact regardless.
_LLM_MAX_SELECTED = 5

# Completion budgets include reasoning as well as the short tool-name answer.
_ROUTER_TOKEN_BUDGET = 1024

# Common English stop-words excluded from keyword matching.
_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "must", "can", "could", "i", "me", "my",
    "you", "your", "he", "she", "it", "we", "they", "them", "this",
    "that", "what", "which", "who", "when", "where", "how", "not", "no",
    "so", "if", "or", "and", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "into", "about", "up", "out",
    "off", "over", "just", "also", "very", "too", "some", "any", "all",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")

# Fold German umlauts and ß before tokenising. Without this "lautstärke"
# becomes ["lautst", "rke"] and "künstliche" becomes ["k", "nstliche"], so
# keyword routing misses German tool names and descriptions.
_UMLAUTS = str.maketrans({
    "ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss",
    "Ä": "ae", "Ö": "oe", "Ü": "ue", "ẞ": "ss",
})


def _fold_umlauts(text: str) -> str:
    return (text or "").translate(_UMLAUTS)


def _tokenise(text: str) -> List[str]:
    """Lowercase, fold umlauts, split on non-alphanumeric boundaries.

    Stop-words are removed after folding so German function words behave the
    same as their English counterparts.
    """
    return [
        t for t in _TOKEN_RE.findall(_fold_umlauts(text).lower())
        if t not in _STOP_WORDS
    ]

# Backends own at most one complete catalogue. The factory retains only its
# latest configured embedding backend; other callers own their own lifetimes.
_TOOL_EMBEDDING_CACHE: "weakref.WeakKeyDictionary[object, tuple]" = weakref.WeakKeyDictionary()
_TOOL_EMBEDDING_CACHE_LOCK = Lock()
_TOOL_EMBEDDING_CACHE_MAX_BYTES = 4 * 1024 * 1024


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_tool_keywords(name: str, description: str) -> set:
    """Build a keyword set from tool name (camelCase-split) and description."""
    name_tokens = _TOKEN_RE.findall(_fold_umlauts(_CAMEL_RE.sub(" ", name).lower()))
    desc_tokens = _tokenise(description)
    return set(name_tokens) | set(desc_tokens)


def _tool_summary(name: str, description: str) -> str:
    """One-line summary used as embedding input for a tool."""
    readable_name = _CAMEL_RE.sub(" ", name).lower()
    return f"{readable_name}: {description}"


def _ensure_always_included(
    selected: List[str],
    builtin_tools: Dict[str, "Tool"],
    mcp_tools: Dict[str, "ToolSpec"],
) -> List[str]:
    """Append always-included tools if missing."""
    for t in _ALWAYS_INCLUDED:
        if t not in selected and (t in builtin_tools or t in mcp_tools):
            selected.append(t)
    return selected


def _all_tool_names(
    builtin_tools: Dict[str, "Tool"],
    mcp_tools: Dict[str, "ToolSpec"],
) -> List[str]:
    return list(builtin_tools.keys()) + list(mcp_tools.keys())


# ---------------------------------------------------------------------------
# Strategy: keyword
# ---------------------------------------------------------------------------

def _select_keyword(
    query: str,
    builtin_tools: Dict[str, "Tool"],
    mcp_tools: Dict[str, "ToolSpec"],
) -> List[str]:
    """Score tools by keyword overlap; return those with score > 0."""
    query_tokens = set(_tokenise(query))
    if not query_tokens:
        # Empty/tokenless input: no tool evidence, so do not expose the
        # catalogue. The reply/planner path handles the turn.
        return []
    expanded_tokens = set(query_tokens)
    for token in query_tokens:
        expanded_tokens.update(_QUERY_SYNONYMS.get(token, ()))

    scored: List[tuple] = []

    for name, tool in builtin_tools.items():
        kw = _build_tool_keywords(name, tool.description)
        score = len(expanded_tokens & kw)
        scored.append((name, score))

    for name, spec in mcp_tools.items():
        kw = _build_tool_keywords(name, spec.description)
        score = len(expanded_tokens & kw)
        scored.append((name, score))

    matched = [(name, score) for name, score in scored if score > 0]
    if not matched:
        debug_log("Keyword tool selection: no matches; no tools selected", "planning")
        return []

    # Rank by score and keep a bounded shortlist. Ties are stable by name so
    # repeated calls do not shuffle the allow-list.
    matched.sort(key=lambda item: (-item[1], item[0]))
    selected = [name for name, _score in matched[:_MAX_KEYWORD_TOOLS]]
    selected = _ensure_always_included(selected, builtin_tools, mcp_tools)

    debug_log(
        f"Keyword tool selection: {len(selected)}/{len(builtin_tools) + len(mcp_tools)} "
        f"tools selected (bounded keyword fallback)",
        "planning",
    )
    return selected


# ---------------------------------------------------------------------------
# Strategy: embedding
# ---------------------------------------------------------------------------

def _select_embedding(
    query: str,
    builtin_tools: Dict[str, "Tool"],
    mcp_tools: Dict[str, "ToolSpec"],
    embedding_backend: LLMBackend,
    embed_model: str,
    embed_timeout_sec: float,
) -> List[str]:
    """Rank tools by cosine similarity between query and tool description embeddings."""
    import numpy as np

    # Embed the query.
    query_vec = embedding_backend.embed(query, embed_model, timeout_sec=embed_timeout_sec)
    if query_vec is None:
        debug_log("Embedding tool selection: failed to embed query, falling back to all tools", "planning")
        return _all_tool_names(builtin_tools, mcp_tools)

    query_arr = np.array(query_vec, dtype=np.float32)
    q_norm = np.linalg.norm(query_arr)
    if q_norm > 0:
        query_arr = query_arr / q_norm

    # Embed each tool description and compute cosine similarity.
    similarities: List[tuple] = []

    all_tools: Dict[str, str] = {}
    for name, tool in builtin_tools.items():
        if name in _ALWAYS_INCLUDED:
            continue
        all_tools[name] = _tool_summary(name, tool.description)
    for name, spec in mcp_tools.items():
        all_tools[name] = _tool_summary(name, spec.description)

    catalogue_key = (embed_model, query_arr.size, tuple(all_tools.items()))
    cached_vectors = None
    with _TOOL_EMBEDDING_CACHE_LOCK:
        try:
            cached = _TOOL_EMBEDDING_CACHE.get(embedding_backend)
            if cached is not None and cached[0] == catalogue_key:
                cached_vectors = cached[1]
            else:
                _TOOL_EMBEDDING_CACHE.pop(embedding_backend, None)
        except TypeError:
            # External backends without weak-reference support work uncached.
            pass
    if cached_vectors is None:
        cached_vectors = []
        cacheable = True
        cache_bytes = len(embed_model.encode("utf-8"))
        for name, summary in all_tools.items():
            tool_vec = embedding_backend.embed(
                summary, embed_model, timeout_sec=embed_timeout_sec,
            )
            if tool_vec is None:
                cacheable = False
                continue
            tool_arr = np.array(tool_vec, dtype=np.float32)
            if tool_arr.shape != query_arr.shape or not np.isfinite(tool_arr).all():
                cacheable = False
                continue
            t_norm = np.linalg.norm(tool_arr)
            if t_norm > 0:
                tool_arr = tool_arr / t_norm
            cache_bytes += (
                tool_arr.nbytes + len(name.encode("utf-8"))
                + len(summary.encode("utf-8"))
            )
            cached_vectors.append((name, tool_arr))
        if cacheable and cache_bytes <= _TOOL_EMBEDDING_CACHE_MAX_BYTES:
            with _TOOL_EMBEDDING_CACHE_LOCK:
                try:
                    _TOOL_EMBEDDING_CACHE[embedding_backend] = (catalogue_key, cached_vectors)
                except TypeError:
                    pass
        debug_log("Embedding tool catalogue rebuilt", "planning")
    else:
        debug_log("Embedding tool catalogue served from cache", "planning")

    for name, tool_arr in cached_vectors:
        sim = float(np.dot(query_arr, tool_arr))
        similarities.append((name, sim))

    if not similarities:
        debug_log("Embedding tool selection: no tool embeddings produced, falling back to all tools", "planning")
        return _all_tool_names(builtin_tools, mcp_tools)

    # Sort by similarity descending.
    similarities.sort(key=lambda x: x[1], reverse=True)

    # Select tools using a relative threshold: keep tools whose similarity is
    # within _RELATIVE_THRESHOLD of the best match.  This adapts to the actual
    # score distribution — a flat 0.3 cutoff lets everything through because
    # nomic-embed-text gives high baseline similarity across all tools.
    top_sim = similarities[0][1]
    cutoff = top_sim * _RELATIVE_THRESHOLD
    selected = [name for name, sim in similarities if sim >= cutoff]

    # Always return at least _MIN_SELECTED tools (the top-N by similarity).
    if len(selected) < _MIN_SELECTED:
        selected = [name for name, _ in similarities[:_MIN_SELECTED]]

    selected = _ensure_always_included(selected, builtin_tools, mcp_tools)

    debug_log(
        f"Embedding tool selection: {len(selected)}/{len(builtin_tools) + len(mcp_tools)} tools "
        f"(top sim={top_sim:.3f}, cutoff={cutoff:.3f})",
        "planning",
    )
    return selected


# ---------------------------------------------------------------------------
# Strategy: llm
# ---------------------------------------------------------------------------

def _select_llm(
    query: str,
    builtin_tools: Dict[str, "Tool"],
    mcp_tools: Dict[str, "ToolSpec"],
    llm_backend: LLMBackend,
    llm_model: str,
    llm_timeout_sec: float,
    context_hint: Optional[str] = None,
    transcript_context: str = "",
) -> List[str]:
    """Ask a lightweight LLM call which tools are relevant.

    ``context_hint`` is an optional compact summary of what the main assistant
    can already see at reply time (current local time, user's resolved
    location, recent dialogue). When provided, the router is told that any
    fact visible in that block needs no tool — a query fully answerable from
    the hint should return an empty tools array. This avoids enumerating specific cases
    ("time is known", "location is known") in the prompt: the router sees the
    actual data and judges for itself. Gracefully degrades when the hint is
    missing or partial (e.g. location failed to resolve) — the router simply
    has less context and falls back to tool-selection on content.
    """
    catalogue_lines: List[str] = []
    for name, tool in {**builtin_tools, **mcp_tools}.items():
        if name in _ALWAYS_INCLUDED:
            continue
        required = (tool.inputSchema or {}).get("required", [])
        requirement = (
            f" (required inputs: {json.dumps(required, ensure_ascii=False)})"
            if required else ""
        )
        catalogue_lines.append(f"- {name}: {tool.description[:120]}{requirement}")
    catalogue = "\n".join(catalogue_lines)

    sys_prompt = (
        "You are a tool router. Interpret the full request using KNOWN FACTS "
        "and RECENT DIALOGUE when present. When the exact answer is visible "
        "in KNOWN FACTS, the requested operation is to answer from those "
        "facts and the tools array must be empty. Given a user query and "
        "a list of available tools, "
        "identify the operation the user wants performed, then pick AT MOST the "
        "5 tools whose capabilities perform that operation. Return JSON with "
        "two fields: requested_operation (the user request translated into a "
        "short English action, preserving the verb and target) and tools "
        "(an array of exact tool names). Prefer fewer (1-3) when the "
        "query is clearly about one thing; never return more than 5. "
        "Return an empty tools array ONLY for pure greetings/small talk OR when the exact "
        "fact needed is already visible in the KNOWN FACTS block below. If "
        "the query depends on data NOT in KNOWN FACTS — the user's logs, "
        "current conditions, web info, files, screen — pick a tool, even "
        "when the phrasing is indirect ('should I order pizza?' → needs the "
        "meal log; 'do I need a jacket?' → needs the weather). Do NOT pick a "
        "tool merely because its domain is loosely adjacent. Prefer a tool "
        "whose required inputs can be supplied from the request or context. "
        "If an operation needs an unknown record identifier, include a "
        "retrieval tool to obtain that identifier rather than guessing it. "
        "If the query asks for DETAILED information on a topic (articles, "
        "explanations, write-ups), include BOTH a search tool AND a page-fetch "
        "tool so the model can follow the chain. "
        "If a RECENT DIALOGUE block is present, read the current query as a "
        "continuation of that dialogue: a short follow-up (e.g. naming a "
        "place, confirming an option, answering a clarifying question the "
        "assistant just asked) should route to the tool that answers the "
        "COMBINED intent across turns, not to an empty tools array. "
        'Example shape: {"requested_operation": "short description", '
        '"tools": ["exact_tool_name"]}. Every tool entry is a string, '
        'never an object. When known facts answer the query, return '
        '{"requested_operation": "answer from known facts", "tools": []}. '
        "A transcript or dialogue can identify the subject without supplying the answer. "
        "A mentioned name, an unanswered question, or an answer to a different question "
        "does not answer the current request. Resolve the subject first, then choose "
        "tools for the information or action still needed. "
        "Output only the JSON object, without code fences."
    )
    hint_section = ""
    if context_hint and context_hint.strip():
        raw_hint = context_hint.strip()
        # The hint builder emits two optional subsections: a time/location
        # fact line, and a "Recent dialogue (short-term memory):" block.
        # Surface them under router-specific labels so the prompt above can
        # refer to them by name without the caller having to know.
        dialogue_marker = "Recent dialogue (short-term memory):"
        if dialogue_marker in raw_hint:
            facts_part, _, dialogue_part = raw_hint.partition(dialogue_marker)
            facts_part = facts_part.strip()
            dialogue_part = dialogue_part.strip()
            blocks: list[str] = []
            if facts_part:
                blocks.append(
                    "KNOWN FACTS (the main assistant can already see these at "
                    "reply time, so no tool is needed to surface them):\n"
                    f"{facts_part}"
                )
            if dialogue_part:
                blocks.append(
                    "RECENT DIALOGUE (most recent last — interpret the current "
                    "query as a continuation of this exchange):\n"
                    f"{dialogue_part}"
                )
            hint_section = "\n\n".join(blocks) + "\n\n"
        else:
            hint_section = (
                "KNOWN FACTS (the main assistant can already see these at "
                "reply time, so no tool is needed to surface them):\n"
                f"{raw_hint}\n\n"
            )
    # KV-cache discipline: the mostly-static tool catalogue opens the user
    # prompt (it changes only on an MCP refresh), the dynamic hint (time +
    # dialogue) rides after it, and the query stays the final token. The
    # dynamic hint first would push the divergence to token 1 of the user
    # message and defeat prefix reuse across consecutive router calls.
    user_prompt = (
        f"Available tools:\n{catalogue}\n\n"
        f"{hint_section}"
        f"{transcript_context}\n\n"
        f"User query: {query}\n\n"
        "Requested operation and tools (JSON):"
    )

    try:
        resp = llm_backend.direct(
            llm_model, sys_prompt, user_prompt,
            timeout_sec=llm_timeout_sec,
            num_ctx=CHAT_CONTEXT_TOKENS,
            max_tokens=_ROUTER_TOKEN_BUDGET,
            temperature=0.0,
        )
    except Exception as e:
        debug_log(f"LLM tool selection failed: {e}, falling back to keyword strategy", "planning")
        return _select_keyword(query, builtin_tools, mcp_tools)

    if not resp or not isinstance(resp, str):
        debug_log("LLM tool selection returned empty, falling back to keyword strategy", "planning")
        return _select_keyword(query, builtin_tools, mcp_tools)

    try:
        payload = json.loads(resp)
        if not isinstance(payload, dict):
            raise ValueError("routing response is not an object")
        operation = payload.get("requested_operation")
        names = payload.get("tools")
        if not isinstance(operation, str) or not operation.strip():
            raise ValueError("requested operation is missing")
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise ValueError("tool selection is not an array of names")
    except (ValueError, TypeError):
        debug_log("LLM tool selection returned invalid JSON, falling back to keyword strategy", "planning")
        return _select_keyword(query, builtin_tools, mcp_tools)

    if not names:
        debug_log("LLM tool selection returned no tools, including only mandatory tools", "planning")
        return _ensure_always_included([], builtin_tools, mcp_tools)

    known = set(builtin_tools.keys()) | set(mcp_tools.keys())
    selected: List[str] = []
    for name in names:
        if name in known and name not in selected:
            selected.append(name)

    if not selected:
        debug_log("LLM tool selection matched nothing, falling back to keyword strategy", "planning")
        return _select_keyword(query, builtin_tools, mcp_tools)

    # Hard cap — a chatty router that ignores the prompt cap must not bloat
    # the downstream tool list. Preserve order (model's ranking).
    if len(selected) > _LLM_MAX_SELECTED:
        selected = selected[:_LLM_MAX_SELECTED]

    selected = _ensure_always_included(selected, builtin_tools, mcp_tools)

    debug_log(f"LLM tool selection: {len(selected)}/{len(known)} tools selected", "planning")
    return selected


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def select_tools(
    query: str,
    builtin_tools: Dict[str, "Tool"],
    mcp_tools: Dict[str, "ToolSpec"],
    strategy: ToolSelectionStrategy = ToolSelectionStrategy.ALL,
    *,
    llm_backend: Optional[LLMBackend] = None,
    llm_model: str = "",
    llm_timeout_sec: float = 8.0,
    embedding_backend: Optional[LLMBackend] = None,
    embed_model: str = "",
    embed_timeout_sec: float = 10.0,
    context_hint: Optional[str] = None,
    transcript_context: str = "",
) -> List[str]:
    """
    Return a list of tool names relevant to *query*.

    Args:
        query:              User's text query.
        builtin_tools:      Registry of builtin Tool instances.
        mcp_tools:          Registry of discovered MCP ToolSpec entries.
        strategy:           ToolSelectionStrategy enum value.
        llm_backend:        Chat backend (needed for "llm" strategy). Construct
                            from settings via ``get_llm_backend(cfg)``.
        llm_model:          Chat model name (needed for "llm" strategy).
        llm_timeout_sec:    Timeout for the LLM call.
        embedding_backend:  Embedding backend (needed for "embedding" strategy).
                            Construct via ``get_embedding_backend(cfg)``.
        embed_model:        Embedding model name (needed for "embedding" strategy).
        embed_timeout_sec:  Timeout for embedding calls.
        context_hint:       Optional facts/dialogue surface for the LLM router.

    Returns:
        List of tool name strings.
    """
    if strategy == ToolSelectionStrategy.KEYWORD:
        return _select_keyword(query, builtin_tools, mcp_tools)
    elif strategy in (ToolSelectionStrategy.EMBEDDING, ToolSelectionStrategy.LLM):
        # Phase 20: no LLM/embedding tool selection. Routing is deterministic
        # and optional embeddings are for memory search, not tool picks.
        debug_log("LLM/embedding tool selection disabled; using keyword selection", "planning")
        return _select_keyword(query, builtin_tools, mcp_tools)
    else:
        return _all_tool_names(builtin_tools, mcp_tools)
