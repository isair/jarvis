---
name: spec-dictation
description: 'Use for changes or reviews involving hold-to-dictate hotkeys, capture, transcription, paste and history.'
paths:
  - src/jarvis/dictation/**
  - src/desktop_app/dictation_history.py
  - tests/test_dictation*.py
---

Read the [behaviour contract](references/contract.md) before changing or reviewing `src/jarvis/dictation/**` or related behaviour. Keep dictation independent of assistant commands while sharing Whisper. Release only the capture pause owned by dictation.
