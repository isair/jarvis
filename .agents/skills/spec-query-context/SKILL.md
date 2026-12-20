---
name: spec-query-context
description: "Use when changing or reviewing transcript comparison evals, replay isolation and scoring."
paths:
  - evals/*query_context*.py
  - tests/test_query_context_comparison.py
---

- Compare frozen rewrite, raw utterance and raw plus production `SpeechContext` with identical synthetic dialogue and fresh in-memory stores. Replay production routing, planning and replies with fixture-only tools. The recorder observes requests without injecting context. Directed fixtures cannot qualify wake or intent accuracy.
- Restrict replay to loopback, reject embedded credentials, queries and fragments, disable proxies and redirects, and omit keys, headers and settings from reports. Keep native and compatible protocols distinct.
- Rotate arms, match reasoning settings, temperature zero and production caps. Record timeout overrides and cache use. Include rewrite latency.
- Count every trial. Require valid responses throughout, exact ordered tool effects, schema-valid arguments, grounded facts and distinct requested quantities. A recovered router miss is separate from invalid requests or duplicate effects. Report overall and successful latency, and token means only for complete usage with sample counts.
