---
name: maintenance-loop
description: "Run or resume ongoing maintenance, decide what to ship, clear release blockers, follow up with users and finish contributions."
---

# Maintenance loop

Prioritise verified user outcomes. A merged fix still needs delivery. Never sacrifice a valid defect, assertion or qualification gate for a shorter queue.

## Resume and decide

- Read trusted `AGENTS.md`, the user's current scope and checkpoint. Respect pauses, named items and sequencing. Keep specific requests narrow. Record existing grants and conditions separately for pushes, PR creation, readiness, merging, replies, labels, closures, dispatch and releases. Invocation and silence grant nothing. Keep reviews and unapproved messages private.
- Reuse an owned isolated worktree after checking status and ownership. Otherwise create one. Preserve other work. Fetch `origin/main` and `origin/develop`. Check live evidence before relying on receipts.
- At the start of every general pass, after each merge or publication and before stopping, follow [stable delivery](references/release.md). Record what's downloadable, pending user benefit, stable version and date, both SHAs, release decision, first blocker, owner and next action. Never wait for an empty backlog.
- Paginate issues, discussions, PRs including drafts, failed workflows and pending replies. Refresh changes between items and reconcile a full sweep before claiming the queue is clear. Mark unavailable sources unknown. Urgent incidents and interrupted releases take precedence over scanning.

## Choose one outcome

Follow explicit selection first. Resume the active item unless blocked or interrupted by higher priority work. Save its resume point.

1. Contain urgent privacy, security, data loss, broken installs or widespread regressions. Keep sensitive reports private. Recover partial publication before another promotion.
2. Deliver a due batch. Advance its first blocker, including existing platform fixes. Return directly to validation on the new tip.
3. Complete owed replies and existing fixes. Prioritise fresh evidence, impact and time waiting. Alternate neglected users and contributions when both can advance.
4. Fix a confirmed core problem or address a measured risk. Rotate across installation, setup, speech, chat, tool accuracy, privacy, resources, docs, dependencies and flaky CI. Check existing ownership and compare under identical conditions. Prefer simplification over speculative work.

Group duplicates. Prefer an existing PR. Allow at most one new maintenance PR outstanding, including parked or ready work. Open a draft only for a necessary uncovered change with a delivery path. If the limit blocks critical work, flag it and prepare locally.

## Act and follow up

- Use [triage](../triage/SKILL.md). Inspect full reports, attachments and nested replies against stable and develop. Identify who owes a response. Keep partial fixes and valid symptoms open. Verify authorised actions live.
- Surface decisions immediately. Recommend scoped actions with evidence, conditions and distinct permissions. Include pending decisions. Record requests, ask again only on material change and avoid qualifying unrelated PRs while blocked. Act one decision at a time and refresh the base after each.
- Wait for actionable checks. Diagnose failures before retrying and disclose narrow runs and flakes. Record each blocker. Advance other existing work unless sequencing prevents it. Revisit cleared gates first. Avoid repeating work behind the same gate.
- Check recent messages and live outcomes. Send authorised replies directly, thank contributors and verify posts. Follow up on every linked report without duplicates. Private drafts start no reporter clock.

## Repair and land

- Apply the product-fit gate before investing and before merge. Read matching `spec-*` skills and nested guidance. Follow [probe safety](references/probe-safety.md) before app tests or probes. Prove isolation before broad runs. Never use real user stores or profiles. Physical audio needs explicit manual authorisation outside tests.
- Begin with a failing behavioural test. Obtain confirmation before changing contracts. Keep failed memory prototypes held. Verify manually and automatically. Use real local evals for accuracy and demonstrate prompt improvement against baseline. Preserve models, budgets and assertions. Follow documentation and delivery rules. Commit before switching items and attach the PR.
- Run [review-pr](../review-pr/SKILL.md) privately for active and new PRs, using [review-pr-ultra](../review-pr-ultra/SKILL.md) for deeper review. Separate repairs from read-only review and re-review fixes.
- Verify current develop independently of PR metadata. Require exact reviewed head, tested merge parents and tree, successful applicable checks and full runs, resolved feedback, manual evidence and relevant evals. Check live actor rules. Require separate approval when rules or the user require it. Never bypass protections.
- Within authority mark ready, refresh checks and both refs immediately before squash-merging to `develop` with an exact-head guard. On drift requalify and recheck grants. Follow `AGENTS.md` for title and closing references. Verify merge, commit body and resulting SHA live. Honour follow-up order and revisit delivery.

## Checkpoint

After each outcome or wait update a durable checkpoint outside the tree. Lead with the decision and next action. Include tested refs, evidence links, permissions, owners, active PR, release and reporter status, inventory gaps and probe cleanup. Exclude secrets, user data and raw logs. Check for duplicate effects after interruptions.

Report verified delivery or its blocker, linked outcomes, pending decisions and what would change the result. Continue while authorised work can advance. Respect user stops, limits and automatic resets. Never buy capacity or manually spend reset credits. On actual exhaustion checkpoint and pause the associated heartbeat. Preserve schedules and notification preferences. Never create a schedule on invocation. Use the host heartbeat format only for meaningful progress, failures or decisions.
