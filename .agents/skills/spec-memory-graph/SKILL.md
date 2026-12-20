---
name: spec-memory-graph
description: "Use when changing or reviewing knowledge graph branches, warm profile invalidation, fact extraction and consolidation."
paths:
  - src/jarvis/memory/graph*.py
  - src/desktop_app/memory_viewer.py
  - tests/test_graph*.py
  - evals/test_graph*.py
---

- Seed only missing fixed IDs. Protect root, User, Directives and World. Preserve unclassified root notes outside the profile. Open initialised graphs without writes. Validate parents and reject cycles. Roll back on failure. Notify listeners only after commit outside locks.
- Profile only User and Directives within separate bounds and a consistent read snapshot. Use the database path and persisted revision. Invalidate transactionally across owners on inserts, replacement, deletions and moves into or out of either branch. Access-only touches and World edits leave it valid. Missing revision means rebuild without caching.
- Extract from the committed diary row and stored UTC date. Reject malformed or invented protocol fragments individually. Independently review untrusted original-language source and indexed candidates without proposed branches. Retain only `DURABLE` facts with matching branch, subject, relationship and time. Never retag. Missing, duplicate, malformed or incomplete review skips the whole graph cycle without retries or diary loss. Preserve ongoing directives across reported speech, respecting cancellation. Exclude quoted commands, one-off tasks, request history and assistant self-descriptions.
- Pin traversal and deduplication to the classified subtree. Run inference outside write locks. Validate the whole rewrite and compare source data before replacing. On rejection append only new facts to live data. Never recreate deleted nodes. Reject stale consolidation and splits. Graph failures must preserve the diary.
