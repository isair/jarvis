---
name: spec-desktop-app
description: "Use when changing or reviewing tray startup, daemon supervision, bundled updates, issue reports and the memory viewer."
paths:
  - src/desktop_app/app.py
  - src/desktop_app/__main__.py
  - src/desktop_app/*tray*.py
  - src/desktop_app/updat*.py
  - src/desktop_app/issue_report.py
  - tests/test_issue_report_flow.py
  - src/desktop_app/memory_viewer.py
  - tests/test_memory_viewer*.py
  - tests/test_updater.py
  - tests/test_diary_import*.py
---

- Check only configured providers. Auto-start local Ollama only when needed. For compatible endpoints check reachability. Keep setup cancellation terminal. Run smoke initialisation offscreen and require actual success.
- Bundles own a daemon thread, development owns a subprocess. Marshal UI work onto Qt. Block re-entrant Stop and replacement while stopping. Retain timed-out workers until drained. Reset the face to `ASLEEP` whenever the daemon stops. Reject stale callbacks on restart.
- Offer updates in bundles only. On the stable channel, offer the highest compatible version above the installed version and show changelogs in descending version order. Compare develop builds by commit.
- On Linux use the tar `data` filter and require a real `Jarvis` payload directory. Preserve contained library links and executable bits. Preserve macOS framework links with `ditto`. Never install failed or cancelled downloads. Ignore queued callbacks after cancellation and clean cancelled staging only after the worker exits. Once handed off, retain installer staging and complete restart.
- Scrub all report fields and optional logs locally. Keep a review step before sharing because automated redaction can miss secrets.
- Before any memory access require loopback Host, same-origin Origin and Referer when supplied, and reject cross-site Fetch Metadata. Keep assets local. Render stored text and streamed progress literally. Fall back to the browser without a placeholder window.
- Close each import's temporary diary connection even on disconnect. Isolate summary failures. Keep shared graph and viewer server alive until quit.
