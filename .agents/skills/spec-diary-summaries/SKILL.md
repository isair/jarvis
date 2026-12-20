---
name: spec-diary-summaries
description: "Use when changing or reviewing diary flushes, summary attribution, rewrite sweeps and topic maintenance."
paths:
  - src/jarvis/memory/conversation.py
  - src/desktop_app/diary_dialog.py
  - evals/test_diary_summariser*.py
  - tests/test_diary_pending*.py
  - tests/test_diary_generation_budget.py
  - evals/test_diary_pending_snapshot.py
---

- Serialise flushes per dialogue. Freeze pending messages and watermark together. Fold chronological batches through the previous summary under one deadline. Stream only the final pass. Publish the complete snapshot and advance only its watermark under the mutation lock. Keep later arrivals pending even within the same clock tick.
- Resume private passes only for the same source, day, initial row and generation settings. Invalidate on clear, restore, rewind or explicit save. Aborted or superseded work cannot commit. Preserve text if indexing fails.
- In every language, omit deflections, retain user intent and final outcomes, attribute assistant claims, separate topics and preserve user declarations embedded in requests with subject, time and corrections. Requests alone establish no fact.
- Bulk cleanup is explicit. Fence input, preserve language, timestamp and unrelated content. Skip empty or failed rewrites. Isolate errors per row, update changed tags only and refresh embeddings after commit. Emit counts and status without raw content. Exercise pending batches, shutdown retry and multilingual hygiene evals.
