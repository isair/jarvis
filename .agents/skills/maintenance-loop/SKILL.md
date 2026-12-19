---
name: maintenance-loop
description: >
  Run or resume Jarvis maintenance across issues and pull requests. Take one
  user-facing problem at a time from triage through review and authorised delivery.
---

# Jarvis maintenance loop

The primary goal is a high-quality, reliable, coherent Jarvis product. Reaching
zero open issues and pull requests is secondary. Resolve genuine problems,
consolidate duplicates and identify unsuitable or superseded work without
closing valid defects, hiding blockers, weakening assertions or merging
unqualified features to improve queue counts.

## Resume safely

1. Read `AGENTS.md`, the current conversation and the existing checkpoint.
   Use paths and scope supplied by the user or automation. If no checkpoint
   exists, create a durable task artifact outside the source tree and record
   its location. Keep machine-specific state out of this skill.
2. Reuse the loop's isolated worktree. Inspect its branch, status and ownership
   before changing anything. Preserve unfinished work and another session's
   changes; do not switch or reset their checkout. If no suitable worktree
   exists, create an isolated one using the available worktree tooling.
3. Follow the user's active usage policy. Apply a budget or percentage cutoff
   only when requested. When the user relies on automatic resets, continue
   across weekly usage thresholds. Do not manually consume reset credits or
   purchase capacity without authorisation. If ordinary usage actually becomes
   unavailable, checkpoint and pause the associated heartbeat through the
   automation tool, then report completed work and what remains.
4. Refresh live GitHub state and `origin/develop`. Treat checkpoint facts as
   leads, not evidence of current heads, checks or issue status.

Use the authority already provided for each action. Send explicitly authorised
reporter replies directly. Keep code reviews and unapproved replies or closure
messages private. Merging a PR and publishing a release each require their own
authorisation.

## Select one active problem

Follow the user's current selection of work. Otherwise resume the active item
in the checkpoint. If there is none, prioritise an existing issue or PR that
can reach its next user-visible outcome. Review,
repair or finish that work before starting a new change. Group reports of the
same defect under one active item and reuse the existing fix.

Keep one active item and at most one new maintenance PR in flight. Open a draft
when the active problem needs a change and the path to review and delivery is
clear. Park unrelated drafts and proposals. When the active item reaches a
review, approval or evidence gate, finish any remaining authorised work on it.
Record who or what can unblock it. If the gate cannot be cleared within the
current scope, leave new drafts on hold. Move to another existing item that
can advance within that scope. Stop the loop only once the remaining
authorised work has no actionable next step.

## Triage the selected problem

Use [triage](../triage/SKILL.md) for issue and discussion diagnosis. When a
queue sweep is requested or needed to find the next item, page through the
open issues and PRs, including drafts and contributions. Use the inventory to
select work and identify duplicate or superseded proposals. Do a full review
for the selected PR. Read its description, diff, linked issues, threads,
attachments and checks, and compare it with current `develop`. Record any
unavailable evidence and preserve the pins for subsequent review.

Give the selected reports a clear disposition. Link duplicates to their
canonical report. Keep valid unresolved symptoms open with the evidence or
decision needed next. Distinguish a fix waiting on develop from one available
in a verified release. Apply labels, replies or closures only where authorised.

## Resolve the active problem

Prefer confirmed core failures and useful fixes or simplifications already
proposed in PRs over optional features. Assess user impact, confidence in the
reproduction, effort, regression risk and dependencies. Meaningful test
consolidation and removal of unnecessary code are worthwhile outcomes; fewer
tests alone is not evidence of improvement.

Apply the **Product vision and scope** gate in `AGENTS.md` before selecting
implementation or repair work. Record a brief product-fit rationale alongside
the retained item's disposition: user benefit, fit with the shared voice/chat
experience, simplest existing alternative and material complexity cost. Reassess
optional or overlapping proposals before spending effort making them mergeable;
technical repairability alone does not make a feature worth adding. Keep genuine
core defects actionable while scope decisions are considered.

When the active problem needs a change:

1. Establish the reproduction and read applicable `spec-*` skills and references. Use TDD for
   code changes: demonstrate failing observable behaviour before implementing
   the general solution. Follow the repository's privacy, language and single
   source of truth requirements.
2. Before any app tests or probes, read
   [probe safety](references/probe-safety.md). Qualify isolation before broad
   runs. Never edit the user's diary, graph, configuration or browser profiles
   as test data. Keep failed memory prototypes held and their assertions intact.
3. Implement the smallest complete solution. Update affected specs, technical
   documentation and `docs/llm_contexts.md` as required by `AGENTS.md`. Keep the
   README concise and about user outcomes. If the solution changes a specified
   contract, obtain the required user confirmation before merging; present a
   concrete reviewable proposal and identify the affected spec.
4. Run appropriate automated and manual checks. For changes affecting agent
   accuracy, run relevant real local evals. Prompt changes require an eval
   demonstrating the baseline and improvement, adding a case first if needed.
   Never relax assertions, exclude a supported model or confuse a warmup,
   mocked response or unit pass with live accuracy qualification.
5. Commit the completed fix before moving to another item. Use a Conventional
   Commit PR targeting `develop`, keep its title and body accurate, and attach
   it to the task. Website-only changes use `docs:` or `chore:`.

## Review and merge gate

Run [review-pr](../review-pr/SKILL.md) privately after creating a PR and for
the active existing PR. Use [review-pr-ultra](../review-pr-ultra/SKILL.md)
when the change warrants deeper review. Keep the review receipts private.

Merge only within existing user authorisation, after all of these are true:

- The final changeset passes `AGENTS.md`'s product-fit gate. Its user benefit
  justifies the added complexity; unresolved product-scope questions block
  feature merges even when technical checks pass.
- The final exact head SHA has no unresolved review findings and is qualified
  by appropriate tests, manual checks and relevant live evals.
- The PR is ready, targets `develop`, and its current head matches the reviewed
  SHA. Derive expected checks from the applicable workflows and requirements,
  not just the currently visible rollup. All expected checks and their complete
  workflow runs have finished successfully.
- Check the repository's live rules for the authenticated merge actor. When
  the maintainer authorises an otherwise qualified merge without a separate
  GitHub approval, verify that the account can use the configured maintainer
  merge path. Keep exact-head checks, private review and relevant evals as
  merge gates on that path. A platform restriction that still applies gates
  that PR.
- Refresh both PR and base immediately before merging. Qualification covers
  the current `develop` base. If the head or base changes, reassess, refresh
  affected tests and review before proceeding. Use an exact-head merge guard.

Verify the resulting merge live. Follow the repository squash-title and issue
reference conventions. Diagnose failed or flaky checks before retrying.
Retain the failing runs as evidence.

## Deliver, follow up and checkpoint

Give linked reporters an authorised reply with the latest verified status.
When a release is imminent and an earlier reply adds little, reply once with
the verified delivery status. If a valid symptom remains, keep the report open
and record the next action. For a ready release, check that the develop batch
fits the authorised release scope, then use the batching and fast-forward
rules in `AGENTS.md`. Verify the release and referenced issue closures live.

Record the active issue or PR, tested head and develop, check and review
receipts, reporter follow-up, release status and the next action or gate.
Preserve ownership and cleanup instructions for running probes. A prepared
draft and passing tests are intermediate results. Close out the item with
its verified user outcome or an explicit disposition before choosing the
next one.

Refresh usage and live state before continuing. Stop when no remaining
authorised work can advance, the user's usage gate is reached, or the user
stops or redirects the loop. Report the concrete blocker and what clears it.
Keep the outcome, outstanding work and scope in the checkpoint.

For scheduled wakes, stay quiet on unchanged or non-actionable state. Notify
only meaningful progress, completion, failure or a required decision using the
host's heartbeat format. Do not create a schedule merely because this skill
was invoked. Preserve the existing schedule and notification preferences when
updating an authorised automation.
