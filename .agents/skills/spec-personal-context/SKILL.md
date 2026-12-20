---
name: spec-personal-context
description: "Use when changing or reviewing weather places, GeoLite2 detection and evidence for missing personal tool inputs."
paths:
  - src/jarvis/reply/personal_context.py
  - tests/*personal_context*.py
  - src/jarvis/tools/builtin/weather.py
  - tests/tools/builtin/test_weather*.py
  - src/jarvis/utils/location.py
  - tests/*location*.py
  - evals/test_personal_context*.py
---

- Explicit arguments take priority, including false, zero and empty lists. Preserve place qualifiers. With no named place, weather attempts detected coordinates then bounded FAST extraction from the redacted query. Preserve internal punctuation, exclude dates. Use the forecast location's calendar, retaining malformed dates without invented weekdays.
- Respect location disable and manual IP overrides. Use local GeoLite2 and cache negative results. No HTTP lookup. Only allow OpenDNS after automatic local methods fail or for authorised CGNAT resolution. Disabling both must prevent external lookup.
- Only failed calls requesting `missing_context="location"` may use the shared reply resolver. No direct tool memory reads. Cache successes and misses per reply. Allow one extraction/verification pair and one grounded retry per missing input, in planned and ordinary dispatch.
- Prefer current query, then latest explicit user dialogue, then supported home evidence within 180 days. Bound each source separately. Respect selected memory sources. Exclude World, Directives, tool results, hypothetical or quoted claims, visits and third-party facts. Unknown travel or conflicting homes require clarification.
- Require source IDs and literal places, eligible relationships and dates, then complete unique indexed boolean support decisions against the original records. Malformed verification preserves clarification. Label remembered defaults with source and storage date. Never infer current presence or persist a guess.
