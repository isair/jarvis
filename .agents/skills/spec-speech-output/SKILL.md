---
name: spec-speech-output
description: "Use when changing or reviewing Piper and Chatterbox speech, playback cancellation, thinking sound and worker restart."
paths:
  - src/jarvis/output/tts.py
  - tests/test_*tts*.py
  - tests/test_piper*.py
  - src/jarvis/output/tune_player.py
  - tests/test_tune_player.py
---

- Unavailable engines start no worker. Give every request exactly one terminal outcome. Only completed playback runs success callbacks before release. Cancel pending speech immediately. Signal active abandonment without waiting for device locks. Check linked cancellation on admission, after synthesis and during playback.
- Bind controls, observers, echo timing and speaking activity to actual playback identity. Queued cancellation emits no playback event. Stale callbacks cannot affect replacements. Observer failure cannot skip cleanup or strand the queue.
- Stop interrupts active speech and cancels the queue. Keep timed-out workers closed to admission until exit. Old requests cannot join a newer worker.
- Stage Piper downloads in unique siblings and publish atomically after complete transfer. Clean only owned temporary files.
- Loop cached local PCM without dropping seam frames. Fall back to a local indicator. The owning worker manages device operations under the PortAudio lock. Join outside lifecycle locks. Release ownership on start failure or worker exit. Check deferred restart.
