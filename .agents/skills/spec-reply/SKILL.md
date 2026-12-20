---
name: spec-reply
description: "Use when changing or reviewing reply loop, system prompts, memory recall gating, tool recovery, language and cancellation."
paths:
  - src/jarvis/reply/engine.py
  - src/jarvis/reply/enrichment.py
  - src/jarvis/reply/delivery.py
  - tests/test_engine*.py
  - src/jarvis/memory/recall_gate.py
  - tests/*recall_gate*.py
  - src/jarvis/reply/prompts/**
  - src/jarvis/system_prompt.py
  - tests/test_system_prompt*.py
---

## Context and prompts

- Redact first. Keep one size-aware prompt and a cacheable static prefix. Answer first, with at most one gentle quip, never at the user's expense or on serious topics. Clarify uncertain speech. Refresh time and local calendar dates together without dating historical claims from today's clock.
- Carry failed tools from the previous turn into this allow-list only, outside the router cache. Respect enabled sources. Explicit `searchMemory` wins. A concrete plan without it skips enrichment. With no plan, skip for recent tool exchanges only with a tool message and at least half the query's Unicode content words covered in the hot window. On uncertainty allow recall.
- Recheck diary availability each reply. FAST extraction uses live context and topic hints, at most two attempts and 1,024 tokens. Explicit `recall_required=false` clears parameters. Missing decisions preserve usable filters. Keep timeless queries unbounded. See `spec-personal-context` for typed retries.

## Execution and delivery

- Prefer native tools. On unsupported tools switch to text for the session. Keep identical schemas and allow-lists. Reject over-budget batches except for dismissal. Execute calls serially with paired IDs. Use discovered facts for dependent lookups. Seek missing evidence within budget. Only successful results support action claims. Preserve recorded identities and citations through digestion.
- Bound recovery by `agentic_max_turns`. Allow at most one corrective turn for blank content without calls or reasoning. On exhaustion ground the digest in actual outcomes. Strip protocol markers. Follow the request language for silent replies. Render required English speech before output and history, preserving the original on failure.
- Check task cancellation between preparation stages, before cache writes, calls, retries, output and dialogue changes, and after inference. Start no more work. In-flight calls retain deadlines.
- Keep prompt dumps opt-in. Publish privately and atomically (POSIX directories 0700, files 0600). Preserve earlier files on failure. Log exception classes only.
