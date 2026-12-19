---
name: spec-listening
description: 'Use for changes or reviews involving microphone capture, wake words, Whisper warmup, transcripts and interruption.'
paths:
  - src/jarvis/listening/**
  - src/jarvis/utils/audio_capture.py
  - tests/test_listen*.py
  - tests/test_wake*.py
---

Read the [behaviour contract](references/contract.md) before changing or reviewing `src/jarvis/listening/**` or related behaviour. Trace wake detection, transcript buffering and interruption through the active listening mode.
