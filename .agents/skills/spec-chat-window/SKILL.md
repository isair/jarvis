---
name: spec-chat-window
description: "Use when changing or reviewing silent text chat, transcript seeding, IPC submission, Stop and daemon shutdown."
paths:
  - src/desktop_app/chat_window.py
  - tests/test_chat*.py
  - src/jarvis/daemon.py
---

- Accept directed text only while running. Use one worker and the voice query lock, dialogue, redaction and reply flow. Pass `tts=None` and `language=None`. Seed once from redacted history. Show no fabricated messages. Keep the visible transcript in memory.
- Match in-process callbacks and `__CHAT__:` events. Deliver UI updates on the Qt thread. Log accepted queries even on cancellation or failure. Exclude busy or invalid submissions and cancelled or empty answers.
- Stop cancels only the active query. Signal its owning process (`__CHAT_CANCEL__` over stdin for subprocesses). Suppress late results. Do not stop voice or assume in-flight inference has aborted.
- Recheck shutdown under the lock. Close admission before normal or smoke cleanup. Five seconds triggers a warning only. Wait for admitted replies before final diary save and database closure under the same lock.
