---
name: spec-desktop-release
description: "Use when changing or reviewing installer eligibility, release diffs, smoke validation and promotion."
paths:
  - scripts/desktop_release_changes.py
  - .github/workflows/release.yml
  - tests/test_desktop_release_changes.py
  - .github/workflows/release-smoke.yml
---

- Skip installers and publication only for a proven empty or tests-only push. Compare full before/after objects with NUL-delimited paths and rename detection off. A move into tests still deletes runtime code.
- Build on manual dispatch, invalid IDs, missing history, timeout or Git failure. Fail if `GITHUB_OUTPUT` cannot receive the decision.
- Only eligible installer jobs may cancel earlier installers. Require build success for develop publication. Preserve serial stable release analysis on main.
- Default smoke runs to validation only. Require explicit promotion from `develop`, its freshly verified tested tip and `main` ancestry. Publish the draft only after every platform installer uploads successfully.
