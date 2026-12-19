---
name: spec-timer
description: 'Use for changes or reviews involving countdown timers, cancellation, alarm delivery and dismissal.'
paths:
  - src/jarvis/tools/builtin/timer.py
  - src/jarvis/timer_events.py
  - src/jarvis/reply/timer_delivery.py
  - src/desktop_app/timer_alarm_dialog.py
  - tests/tools/builtin/test_timer*.py
  - src/jarvis/daemon.py
  - tests/test_timer*.py
  - tests/test_hot_window_timer_ownership.py
---

Read the [behaviour contract](references/contract.md) before changing or reviewing `src/jarvis/tools/builtin/timer.py` or related behaviour. Check ownership of each countdown and alarm across cancellation, expiry, speech and shutdown.
