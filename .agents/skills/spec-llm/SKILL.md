---
name: spec-llm
description: "Use when changing or reviewing LLM and embedding backends, model tiers, protocol translation, deadlines and fallbacks."
paths:
  - src/jarvis/llm/**
  - tests/test_llm*.py
  - tests/test_provider*.py
---

## Model tiers

Resolve through `resolve_model`. Keep the [context inventory](../../../docs/llm_contexts.md) current.

| Tier | Field | Contexts |
| --- | --- | --- |
| FAST | `cfg.fast_model` | Intent, routing, tool search, enrichment, graph placement, meal eligibility, max-turn digest |
| CHAT | `cfg.llm_chat_model` | Replies, planning, step resolution, summaries, graph extraction, tool-specific calls, memory and result digests |

- Default FAST to E2B on Ollama and the active chat model on compatible endpoints. Count shared weights once. Prefer saved choices. Treat omitted Ollama tags as `:latest` for catalogue comparison only. Preserve ports, namespaces, variants and literal compatible IDs.
- Resolve chat and embedding providers independently. Never route Ollama through a stale compatible URL. Promote legacy fields only into empty settings and restrict credential file permissions.
- Translate native tools, streaming and structured output at the backend boundary. Keep Ollama `cache_prompt` enabled. Translate GPT-OSS boolean thinking to low/high and preserve explicit levels. Map `response_schema` to `format` or `response_format.json_schema`. On schema rejection retry once without it inside the same deadline. Validate either response.
- Raise `ToolsNotSupportedError` for unsupported tools. Distinguish wrapped read timeouts by exception type from connectivity errors. Return empty results on timeout or ordinary HTTP failure. Propagate actual chat connection failures for backoff. Keep credentials and raw exceptions out of diagnostics.
