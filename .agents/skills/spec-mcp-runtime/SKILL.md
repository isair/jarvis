---
name: spec-mcp-runtime
description: "Use when changing or reviewing MCP stdio discovery, persistent workers, session retries and shutdown."
paths:
  - src/jarvis/tools/external/mcp_*.py
  - tests/test_mcp*.py
---

- Share one worker per server configuration across synchronous discovery and calls. Keep async invocation one-shot. Serialise calls per server while allowing unrelated servers to progress. Use explicit environment overrides and configured PATH first.
- Register before setup. Replace changed configurations only after cleanup drains. Never let stale failures retire newer workers. Retry a dead session once before surfacing `MCPServerSessionError`. Reserve idle expiry for explicitly configured stateless servers.
- Close admission before collecting workers, including pending startup. Join concurrent shutdowns. Cancel wedged work within bounds, release all waiting callers and close logs even on failed entry. Preserve the original exception and report bounded leaf causes. Verify discovery reuse, changed config, failed setup, stale retirement and shutdown races.
