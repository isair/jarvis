---
name: spec-desktop-app
description: 'Use for changes or reviews involving desktop app startup, tray, daemon integration, themes and updates.'
paths:
  - src/desktop_app/app.py
  - src/desktop_app/__main__.py
  - src/desktop_app/*tray*.py
  - src/desktop_app/updat*.py
  - src/desktop_app/themes.py
---

Read the [behaviour contract](references/contract.md) before changing or reviewing `src/desktop_app/app.py` or related behaviour. Keep Qt out of the core. Trace daemon ownership through startup, updates and shutdown.
