---
name: spec-planner
description: 'Use for changes or reviews involving task planning, query decomposition, direct execution and fail-open behaviour.'
paths:
  - src/jarvis/reply/planner.py
  - src/jarvis/reply/compound_query.py
  - tests/*planner*.py
---

Read the [behaviour contract](references/contract.md) before changing or reviewing `src/jarvis/reply/planner.py` or related behaviour. Verify small-model direct execution, advisory plans and fail-open behaviour independently.

Only for historical comparisons, see the [retired evaluator](references/retired-evaluator.md). Its rules do not govern current replies.
