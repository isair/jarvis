---
name: spec-daemon-lock
description: "Use when changing or reviewing daemon ownership, single-instance startup and cross-process activity snapshots."
paths:
  - src/jarvis/daemon_lock.py
  - src/jarvis/daemon.py
  - tests/*daemon_lock*.py
  - src/jarvis/activity.py
  - tests/*activity*.py
---

- Hold the per-user OS lock through initialisation, runtime and cleanup, including smoke startup. Contention exits before changing globals. Treat PID text as diagnostic only. Propagate other failures, close handles on every exit and retain the lock file so contenders use the same inode.
- Keep `activity.py` standard-library only. Start asleep. Serialise local assignment and publication. Close a unique sibling before recording its identity and atomically replacing `jarvis_state`. Replace a symlink itself. On unavailable or invalid snapshots fall back to the latest local state.
- Temporary activity respects protected states. Acquire a token only after publication. Inherit the original restoration state on replacement unless overridden. Release only if both token and snapshot still match. Test a newer publication of the same enum and overlapping speech, query and dictation cleanup.
