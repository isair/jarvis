---
name: spec-tool-registry
description: "Use when changing or reviewing native and text schemas, required arguments, tool retries and resource IDs."
paths:
  - src/jarvis/tools/registry.py
  - src/jarvis/tools/schema.py
  - tests/test_text_tool_schema.py
  - src/jarvis/tools/types.py
  - src/jarvis/reply/planner.py
  - src/jarvis/reply/engine.py
---

- Generate both formats from the same selected built-in and MCP definitions. Preserve Unicode, nested constraints, empty objects, extension metadata and required fields. Escape newline separators for one JSON record per text schema. Use owned copies for constrained generation. Keep `writeOnly` fields out of completed model requests without changing execution.
- Enforce `required` and `dependentRequired` across planner, resolver, recovery and dispatch. Keep discovery and failed-tool carry-over out of the shared router cache. Snapshot prior outcomes before a batch. Coalesce matching actions unless explicitly repeatable. Preserve cross-turn retry protection and full arguments in history.
- Successful tools alone supply complete recorded IDs. Keep at most eight validated kind/ID/label references per result, outside prose digestion and truncation. Carry scrubbed references with paired messages, outside diary and wire-only metadata. Give planning the latest eight in chronological order. Require retrieval or clarification for unresolved identity.
- For `x-jarvis-records` use `spec-record-binding`. Keep declarations identical in native and text catalogues.
