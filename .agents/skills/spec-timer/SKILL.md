---
name: spec-timer
description: "Use when changing or reviewing timer admission, countdown retries, alarm IPC, dismissal and shutdown."
paths:
  - src/jarvis/tools/builtin/timer.py
  - src/jarvis/timer_events.py
  - src/jarvis/reply/timer_delivery.py
  - src/desktop_app/timer_alarm_dialog.py
  - tests/tools/builtin/test_timer*.py
  - src/jarvis/daemon.py
  - tests/test_timer*.py
  - src/jarvis/reply/engine.py
  - evals/test_timer*.py
---

- Keep timers in process only. Run cancellation and announcements outside the mutation lock. Limit to 24 hours and 32 active countdowns including pending notifications. Validate every supplied duration component as finite and flags as booleans before effects. Use one parser for admission and retries. Collapse whitespace in labels and announcements. Strip C0/C1 controls from labels. Cancel by ID, all case-insensitive label matches or explicit all. Return actual IDs and count.
- Compile only requested new timers. Distinguish unknown from empty. Preserve purpose and duration pairings. Ambiguity requires recovery. Compilation bounds creation count and supplies purpose, never duration. Consume a slot only on success.
- Keep distinct ordinals and identified calls in the same batch. On later retries match successful rounded duration and casefolded label regardless of expiry phrasing or units. An unnamed identity may acquire one name. Distinct names stay separate. Preserve invalid arguments for repair.
- Prepare localised, write-only `expiry_announcement` before assistant admission. Use capture language or request prose, independent of written reply overrides. Direct calls without request or locale retain English fallback. Neither tool nor expiry worker performs inference.
- Require column-zero alarm IPC and the owned process capability. Never expose it to the model. Render labels literally. Dismiss matching pending speech and alarms on cancellation. Reject stale stop captures.
- Silence on dismissal, window close or Escape. Enforce independent 30-second caps in the daemon and dialogue. Stop and new timers cancel pending announcements before silencing alarms. Prevent late registration and preserve future countdowns.
- Close admission and signal cancellation before silencing alarms. Use one bounded shutdown deadline. Retain countdown and speech ownership across timeouts. Never wait for the calling worker itself. Drain before replacing the service or releasing engines.
