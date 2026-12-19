---
name: spec-settings-window
description: 'Use for changes or reviews involving desktop settings widgets, config metadata and non-default writes.'
paths:
  - src/desktop_app/settings_window.py
  - tests/test_settings*.py
---

Read the [behaviour contract](references/contract.md) before changing or reviewing `src/desktop_app/settings_window.py` or related behaviour. Derive controls from configuration metadata. Preserve unknown keys and write only non-default settings.
