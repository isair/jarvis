---
name: spec-prompts
description: 'Use for changes or reviews involving system and user prompts, model variants and tool-argument instructions.'
paths:
  - src/jarvis/reply/prompts/**
  - src/jarvis/system_prompt.py
  - tests/test_system_prompt*.py
---

Read the [behaviour contract](references/contract.md) before changing or reviewing `src/jarvis/reply/prompts/**` or related behaviour. Check the affected model variants and execution feedback. Demonstrate prompt improvements with a relevant eval.
