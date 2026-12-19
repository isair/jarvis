---
name: spec-mcp-runtime
description: 'Use for changes or reviews involving MCP stdio sessions, queued calls, retries and server lifecycle.'
paths:
  - src/jarvis/tools/external/mcp_*.py
  - tests/test_mcp*.py
---

Read the [behaviour contract](references/contract.md) before changing or reviewing `src/jarvis/tools/external/mcp_*.py` or related behaviour. Preserve per-server session ownership and serial dispatch. Check transient failure recovery and shutdown.
