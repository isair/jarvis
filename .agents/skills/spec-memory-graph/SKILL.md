---
name: spec-memory-graph
description: 'Use for changes or reviews involving knowledge graph branches, warm profiles, fact extraction and graph updates.'
paths:
  - src/jarvis/memory/graph*.py
  - src/desktop_app/memory_viewer.py
  - tests/test_graph*.py
---

Read the [behaviour contract](references/contract.md) before changing or reviewing `src/jarvis/memory/graph*.py` or related behaviour. Check access rules, stable branch identities and downstream profile consumers before changing graph operations.
