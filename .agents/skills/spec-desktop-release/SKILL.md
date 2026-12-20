---
name: spec-desktop-release
description: "Use when changing or reviewing installer eligibility, release diffs, smoke validation and promotion."
paths:
  - scripts/desktop_release_changes.py
  - .github/workflows/release.yml
  - tests/test_desktop_release_changes.py
  - .github/workflows/release-smoke.yml
  - .github/workflows/build-desktop.yml
  - installer/check_linux_glibc.py
  - jarvis_desktop.spec
  - src/desktop_app/rthook_portaudio.py
  - tests/test_linux_bundle_glibc.py
  - tests/test_missing_portaudio.py
---

- Skip installers and publication only for a proven empty or tests-only push. Compare full before/after objects with NUL-delimited paths and rename detection off. A move into tests still deletes runtime code.
- Build on manual dispatch, invalid IDs, missing history, timeout or Git failure. Fail if `GITHUB_OUTPUT` cannot receive the decision.
- Only eligible installer jobs may cancel earlier installers. Require build success for develop publication. Preserve serial stable release analysis on main.
- Default smoke runs to validation only. Require explicit promotion from `develop`, its freshly verified tested tip and `main` ancestry. Publish the draft only after every platform installer uploads successfully.
- Build Linux x64 on Ubuntu 24.04. Check every bundled ELF against glibc 2.39. Collect `pynput` Xorg backends even on headless builders. Prefer system PortAudio and fall back to the bundle only with ALSA configuration. Ship local speech detector assets and preserve Turbo support.
