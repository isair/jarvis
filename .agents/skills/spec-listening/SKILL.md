---
name: spec-listening
description: "Use when changing or reviewing voice capture, VAD, Whisper, wake names, model warmup, intent, hot windows and stop controls."
paths:
  - src/jarvis/listening/**
  - src/jarvis/utils/audio_capture.py
  - src/jarvis/llm/**
  - src/jarvis/tools/selection.py
  - tests/test_listen*.py
  - tests/test_wake*.py
  - tests/test_hot_window_timer_ownership.py
  - tests/test_speech_listener_playback.py
---

- Keep inference and diagnostics off the audio callback. Use input devices only. Prefer exact then partial names. Validate numeric indices against the current input channels before the permission probe or model warmup. If a saved input is missing or output-only, announce the switch and pin the validated system default for this session. Keep the saved choice. If the default is invalid, stop with Settings guidance. Never try arbitrary inputs or switch on silence, access failure or stream errors. Frame by actual sample rate. Apply VAD and the configured energy floor before recognition. Zero disables the floor. Warmup failure permits lazy loading.
- Use one default Ollama chat window for warmup, direct, streaming and structured calls on both tiers. Include tool helpers, location recovery, digests and background work. Switching windows can reload the same model mid-turn. Keep explicit overrides local to one request. Preserve generation caps, input bounds and deadlines. Skip startup probes in low-power mode.
- Bind audio to its capture generation and playback timing. Drop results invalidated by shutdown or dictation. On both Whisper backends deliver low-confidence events in segment order on the listener thread, checking validity after callbacks. Never dispatch rejected text.
- Match complete Unicode names after canonical composition and case folding. Allow fuzzy matching only for a single-word primary name with at most one extra character. Substitute literal aliases only in the judge copy. Keep recognised requests separate from transcript references.
- Skip ambient judging. Distinguish mentions from address. Allow genuine follow-ups, including short answers to a closing question. Timing alone cannot turn stray fragments into requests. Require a wake signal for low-confidence decisions. On inference failure preserve questions, answers, recovered interruptions and unpunctuated continuations linked to playback. Apply echo rejection before admission. Echo cannot extend it. Activate after echo tolerance and serialise replacement, expiry and shutdown. Stale timers have no effect.
- Prioritise standalone configured stops over playback. Ignore longer literal echoes containing stop. Approximate only whole short controls. Empty configuration disables text interruption. Require consecutive broadband shush frames from the same playback and capture. Interrupt only that request. Alarm stops require capture while ringing.
- Pair accepted text with the latest accepted language, including unknown. Pass spoken delivery separately. The listener owns playback and only matching termination closes the echo window.
- Keep Whisper Medium on Auto by default. TinyASR is an explicit local experiment. Fall back to the configured Whisper model if unavailable. Use only active timer names spoken in the matching completed reply during a follow-up, on the main English pass of at least one second. Keep labels out of logs, dictation, playback, recovery and subsequent turns. Routing and hints confer no action authority. TinyASR exposes no comparable Whisper segment confidence.
