---
name: spec-web-search
description: 'Use for changes or reviews involving webSearch results, ranking, rate limits and untrusted web content.'
paths:
  - src/jarvis/tools/builtin/web_search.py
  - tests/tools/builtin/test_web_search*.py
---

Read the [behaviour contract](references/contract.md) before changing or reviewing `src/jarvis/tools/builtin/web_search.py` or related behaviour. Keep retrieved web content fenced as untrusted data. Distinguish failed retrieval from an empty result.
