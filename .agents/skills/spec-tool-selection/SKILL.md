---
name: spec-tool-selection
description: 'Use for changes or reviews involving tool router candidate selection, catalogue limits and fallbacks.'
paths:
  - src/jarvis/tools/selection.py
  - tests/*tool_selection*.py
---

Read the [behaviour contract](references/contract.md) before changing or reviewing `src/jarvis/tools/selection.py` or related behaviour. Check routing for both small and large catalogues, including missing signals and fallback paths.
