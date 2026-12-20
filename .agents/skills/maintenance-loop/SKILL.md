---
name: maintenance-loop
description: "Run or resume maintenance across issues and pull requests, from triage through private review and authorised delivery."
---

# Maintenance loop

Prioritise verified user outcomes. Never trade a valid defect, test assertion or qualification gate for a shorter queue.

## Resume and select

- Read `AGENTS.md`, current scope and checkpoint. Create a durable checkpoint outside the tree if missing. Reuse the isolated worktree after checking branch, status and ownership. Otherwise create one. Preserve others' changes. Refresh GitHub and `origin/develop`.
- Follow the user's selection, then the checkpoint, then an existing actionable issue or PR. For sweeps paginate the full queue including contributions and drafts. Group duplicates around the existing fix. Prefer confirmed core failures. Record product fit, simpler options, risk and dependencies.
- Keep one active problem and at most one new maintenance draft in flight. Finish authorised steps before parking a blocked item. Record the gate and who can clear it. Hold new drafts while advancing other existing actionable work.
- Use [triage](../triage/SKILL.md) for reports. Inspect selected PRs in full, including linked issues, attachments, feedback and checks. Record missing evidence. Keep valid symptoms open.

## Repair and qualify

- Reproduce against applicable `spec-*` skills. Before any app test or probe follow [probe safety](references/probe-safety.md) and prove isolation. Never use personal stores or browser profiles as fixtures. Keep failed memory prototypes held with assertions intact.
- Start with a failing behavioural test. Apply the smallest complete fix and update affected contracts and docs. Seek confirmation before deviation. Verify manually and automatically. Use real local evals for accuracy, demonstrating baseline and improvement for prompts. Preserve supported models and assertions. Mocks and warmup cannot qualify live accuracy.
- Follow delivery rules, commit before switching items and attach the PR. Run [review-pr](../review-pr/SKILL.md) privately on active and newly opened PRs, using [review-pr-ultra](../review-pr-ultra/SKILL.md) for deeper review. Keep receipts private. Diagnose failures and flakes before retries. Preserve failing runs.

## Merge and deliver

- Require separate authority for merges and releases. Merge only a ready PR to `develop` with product fit settled, findings resolved and tests, manual checks and relevant evals qualified on the reviewed SHA. Derive expected checks from workflows and requirements. Require complete successful runs.
- Verify live rules for the authenticated actor. An authorised maintainer path without separate approval must actually be available. Retain all other gates. Refresh base and head immediately before merging. Reassess changes, retest and review again on drift. Guard the exact head and verify the merge live.
- Check the release batch against authorised scope. Follow `AGENTS.md` for publication and verify release and closures. Send authorised replies directly, once on verified delivery if imminent. Keep unapproved actions private.
- Checkpoint the disposition, SHAs, evidence, probe ownership and cleanup, follow-up, delivery and next gate. Continue while authorised work can advance. Report blockers and what clears them.

Respect requested usage limits and automatic resets across weekly thresholds. Never buy capacity or spend reset credits without approval. On genuine exhaustion checkpoint and pause the associated heartbeat. Stop on user direction. Preserve existing schedules and notification preferences. Never create a schedule from invocation. For scheduled wakes use the host format only for progress, completion, failure or a decision.
