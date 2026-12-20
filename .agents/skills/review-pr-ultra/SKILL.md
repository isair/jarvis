---
name: review-pr-ultra
description: "Use for deep, adversarial or high-risk PR review with five specialists and an independent verifier. Prefer review-pr for routine reviews."
argument-hint: "[PR number or URL]"
---

# Deep review

Follow [review-pr](../review-pr/SKILL.md) and its [verification guide](../review-pr/verification.md) throughout. Coordinate both passes on one pinned snapshot.

Spawn five isolated reviewers in parallel, in waves if necessary. Give each the full diff, path list, PR description, base conventions, trust boundaries and urgent warning rules. Require surrounding code and consumer checks.

1. **Correctness** covers state, invariants, races and regressions.
2. **Security** traces authority, injection, secrets, dependencies and disclosure.
3. **Performance** checks blocking, repeated work, allocations and unbounded resources.
4. **Maintainability** checks product fit, voice/chat integration, coupling, duplication and concrete simplifications.
5. **Completeness** checks failure handling, tests, configuration, migrations, base specifications and docs.

Require path and line, severity, category, confidence, evidence, consequence and remedy. Report only medium or higher confidence. Omit style preferences. Say “No issues found” when clean.

After all five, spawn one independent verifier even on clean results. Obtain its assessment before sharing findings. Have it challenge every claim against callers, controls, framework defaults and contrary evidence. Require VERIFIED, DOWNGRADED with reason, DISMISSED with reason or DUPLICATE with reference.

Report surviving findings once. Missing agents and material disputes are evidence gaps. Return to the shared verdict, freshness and publication rules.
