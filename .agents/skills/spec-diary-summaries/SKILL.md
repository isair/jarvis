---
name: spec-diary-summaries
description: 'Use for changes or reviews involving diary summaries, attribution, hygiene and bulk rewrites.'
paths:
  - src/jarvis/memory/conversation.py
  - src/desktop_app/diary_dialog.py
  - evals/test_diary_summariser*.py
---

Read the [behaviour contract](references/contract.md) before changing or reviewing `src/jarvis/memory/conversation.py` or related behaviour. Check attribution, personal facts and topic boundaries through the stored summary and its downstream consumers.
