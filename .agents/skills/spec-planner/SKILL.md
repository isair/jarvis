---
name: spec-planner
description: "Use when changing or reviewing task planning, memory directives, step resolution and repeated tool actions."
paths:
  - src/jarvis/reply/planner.py
  - src/jarvis/reply/compound_query.py
  - tests/*planner*.py
---

- Plan once after routing and before memory search, with narrowed definitions and the last six non-empty user or assistant messages (200 characters each). Only run when enabled with a model and sufficient query length. A positive no-tool decision with at most eight words can skip to reply-only when enabled. Keep the warm profile.
- Preserve five steps, 1,024 generation tokens including reasoning and configured deadlines. Empty or failed planning yields no plan. Invalid resolution yields no direct call. Preserve ordinary routing and reply fallback. All-declared catalogues follow `spec-record-binding`.
- Require exact registered names. Preserve repeated ordinals. Execute concrete typed arguments directly only after schema and dependency checks. Otherwise give the resolver the redacted request, step, prior results and separate recorded identities. Keep whole observations within 2,000 bytes. History supplies references only.
- Constrain nullable calls with owned schemas where supported. Validate even without format support. Pair each executed request and result by unique ID. Never infer a mutation target from ambiguous prose. Reassess failures without replanning.
