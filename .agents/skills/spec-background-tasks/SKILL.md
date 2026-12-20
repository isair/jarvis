---
name: spec-background-tasks
description: "Use when changing or reviewing background task admission, cancellation, Task Centre and local history."
paths:
  - src/jarvis/tasks.py
  - src/desktop_app/task_centre.py
  - tests/test_background_tasks*.py
  - tests/test_task_centre.py
---

- Disabled means no allocation, replay, submission or desktop UI. Preserve saved records. Use a bounded local executor and the shared conversation and reply engine with silent delivery. Reject invalid limits and empty prompts before admission.
- Keep work queued until it owns the conversation. Recheck cancellation before running. Count cancelled executor placeholders against capacity until drained. Idle and pruning respect outstanding work. Close admission before teardown.
- Persist bounded, redacted prompt/result/error text only. Restore interrupted work as failed without replaying effects. Skip malformed rows independently. Replay valid history to the UI.
- Match in-process and subprocess semantics. Correlate `TASK:` commands with `__TASK__:` submission responses by request ID. Rejection creates no task. Validate identity and status, scrub delivered fields and omit payloads and exception content from diagnostics.
