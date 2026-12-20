---
name: spec-redaction
description: "Use when changing or reviewing secret scrubbing, report privacy and safe UTF-8 console streams."
paths:
  - src/jarvis/utils/redact.py
  - tests/*redact*.py
  - src/jarvis/utils/console.py
  - tests/*console*.py
  - src/desktop_app/issue_report.py
  - tests/test_issue_report_flow.py
---

- Use one ordered, local scrubber for credentials, keys, headers, JWTs, card details, emails, long hex IDs and contextual codes. Remove URI authority credentials before matching email, including repeated `@` and encoded credentials. Preserve host, port and suffix. Check IPv6, punctuation, path-only `@` and long near misses for bounded scanning.
- `redact` scrubs before collapsing and limiting text. `scrub_secrets` preserves structure without truncation. Scrub titles, fields and optional logs before local report review and submission. Pattern matching cannot establish that all secrets are absent.
- Reconfigure each available stream in place with UTF-8 replacement. Preserve ownership of buffers and unsupported streams. Failure on one must allow the other to initialise. Keep captured output out of diagnostics.
