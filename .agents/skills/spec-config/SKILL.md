---
name: spec-config
description: "Use when changing or reviewing configuration paths, migrations, settings forms and first-run setup."
paths:
  - src/jarvis/config.py
  - tests/test_config*.py
  - src/desktop_app/settings_window.py
  - tests/test_settings*.py
  - src/desktop_app/setup_wizard.py
  - tests/test_setup_wizard*.py
  - tests/test_wizard*.py
---

- Resolve every read, write, migration and folder action through `get_config_path()`. Prefer non-empty `JARVIS_CONFIG_PATH` (expand home), then `XDG_CONFIG_HOME`, then `~/.config/jarvis/config.json`. An override isolates the ordinary file.
- Derive settings controls from typed metadata. Preserve unknown keys and literal values, save only non-defaults and round-trip migrations. Keep chat, intent and dictation reasoning independent. Read voice diagnostics from the environment without initialising storage.
- Require explicit opt-in for documents, local skills and background tasks. Malformed paths grant nothing. Only JSON true enables skills or tasks. Keep task service and UI visibility consistent across restarts.
- Ask only for missing setup decisions. Preserve saved choices, distinguish an unavailable backend from an empty catalogue and keep detection off the GUI thread. Check first run, reopening, cancellation, failed detection and navigation with controls expanded.
