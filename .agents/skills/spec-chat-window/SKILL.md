---
name: spec-chat-window
description: 'Use for changes or reviews involving desktop text chat, shared voice history, redaction and daemon IPC.'
paths:
  - src/desktop_app/chat_window.py
  - tests/test_chat*.py
  - src/jarvis/daemon.py
---

Read the [behaviour contract](references/contract.md) before changing or reviewing `src/desktop_app/chat_window.py` or related behaviour. Keep typed and spoken turns in one redacted conversation. Never synthesise speech for a typed reply.
