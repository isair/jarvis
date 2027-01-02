---
name: spec-dictation
description: "Use when changing or reviewing dictation shortcuts, microphone ownership, transcription cleanup, clipboard and history."
paths:
  - src/jarvis/dictation/**
  - src/desktop_app/dictation_history.py
  - tests/test_dictation*.py
  - tests/test_missing_portaudio.py
---

- Hotkey callbacks only queue work. Support modifier-only hold and double-tap hands-free recording. Use monotonic tap windows and elapsed times. Keep Carbon keyboard layout access off the macOS listener thread. Missing optional dependencies must leave voice usable.
- Use independent capture, the shared recogniser without timer hints and an owned listener pause. Prefer exact then partial input-name matches. Use the shared listener selection policy. For a missing or output-only selection, announce and use only the validated system default for that recording. If unavailable, return to idle with Settings guidance. Publish the actual sample rate before stream start. Release capture and pause on failure, stop and shutdown. Ignore retired callbacks.
- Apply whole-word dictionary changes before optional filler removal. Preserve that input on failure or incomplete output.
- Never paste after clipboard failure. Check macOS Accessibility on each paste and deny on uncertainty. Use native events only there. Elsewhere always release shortcut modifiers. Report manual recovery without exception text or assuming no partial insertion. Save history independently. Exercise repeated starts, device loss and disable during transcription with isolated history.
- Distinguish absent `pynput` from keyboard initialisation failure. On Linux suggest checking X11 for backend failure. Keep setup and voice usable without optional keyboard or audio libraries.
