---
name: spec-reply
description: 'Use for changes or reviews involving reply engine loop, enrichment, tool dispatch, cancellation and delivery.'
paths:
  - src/jarvis/reply/engine.py
  - src/jarvis/reply/enrichment.py
  - src/jarvis/reply/delivery.py
  - tests/test_engine*.py
---

Read the [behaviour contract](references/contract.md) before changing or reviewing `src/jarvis/reply/engine.py` or related behaviour. Trace the affected turn from dispatch through tool evidence to final delivery for both chat and voice.
