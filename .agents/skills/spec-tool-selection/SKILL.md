---
name: spec-tool-selection
description: "Use when changing or reviewing initial tool routing, catalogue caching and mid-turn toolSearchTool expansion."
paths:
  - src/jarvis/tools/selection.py
  - tests/*tool_selection*.py
  - src/jarvis/tools/builtin/tool_search.py
  - tests/*tool_search*.py
---

- Select before schema generation. Distinguish known facts, recent dialogue and redacted transcript references. The current request controls the operation. A subject mention supplies no answer. Include retrieval when required identifiers are unknown.
- Default FAST routing validates operation and exact tool names separately. Deduplicate ranked matches, cap at five and append always-available tools. Empty selection is valid. Invalid output, unknown-only results or timeout fall back to keyword selection.
- Embedding query failure falls back to all tools. Cache only complete finite compatible catalogues within budget, keyed by backend, model, dimension and ordered definitions. Invalidate on provider, endpoint or credential changes. Never cache queries or hold locks across inference.
- `toolSearchTool` reruns the configured router, widens the current allow-list and refreshes both schema formats. Retain stop and discovery. Enforce the per-reply cap. Test narrow misses, disabled tools and failed-tool carryover without leaking the expanded catalogue into later replies.
