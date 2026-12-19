---
name: spec-llm
description: 'Use for changes or reviews involving LLM providers, transport, model tiers and embedding backends.'
paths:
  - src/jarvis/llm/**
  - tests/test_llm*.py
  - tests/test_provider*.py
---

Read the [behaviour contract](references/contract.md) before changing or reviewing `src/jarvis/llm/**` or related behaviour. Resolve models by tier and keep provider-specific wire formats behind the backend interface.
