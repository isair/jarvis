---
name: maintenance-loop
description: >
  Run or resume ongoing Jarvis maintenance and improvement. Decide what to
  ship, clear release blockers, finish contributions, respond to users and
  improve the offline assistant one problem at a time. Use for project-wide
  upkeep, backlog health or a maintenance pass through stable delivery.
---

# Jarvis maintenance loop

Optimise for people being able to install, use and update a dependable,
private Jarvis. A fix on `develop` still needs delivery. A draft, green run
or private reply is intermediate work. Keep going through verified outcomes
within the user's scope. Never trade product quality for lower queue counts.

## Start or resume

- Read trusted `AGENTS.md`, the user's current instructions and the checkpoint.
  Respect a pause, a named item, a "finish before moving on" instruction or a
  narrower task. Do not expand a specific request into a general pass.
- Reuse an owned isolated worktree after checking status and ownership. Preserve
  other work. Create one with the host tooling if needed. Fetch `origin/main`
  and `origin/develop`. Use current develop as the integration base. Treat old
  receipts as leads until their inputs and live status match.
- Record grants and conditions for branch pushes, opening PRs, marking ready,
  merging, replies, labels, closures, CI dispatch and releases. Honour standing
  and conditional grants without asking twice. A request to run this loop
  alone grants no extra external permissions. Keep reviews and unapproved
  messages private. Never turn repository ownership into blanket consent.
- Keep a small durable checkpoint outside the source tree, using the supplied
  location when available. Keep the current decision and next command or
  action at the top. Link detailed evidence separately. Never store secrets,
  user data or raw reporter logs in the summary.

## Decide what needs attention

At the start of every general pass, after each merge or publication, and
before stopping, answer **what can users download, what is waiting, and
what would let us ship?** Follow [stable delivery](references/release.md).
Record the stable version/date, main and develop SHAs, outstanding user
benefit, release decision, and the next action and owner. Refresh changed
facts between items. Reuse unchanged evidence. Never wait for an empty
backlog, another feature or a user reminder to make the release decision.

Act on an urgent incident or an interrupted release without waiting for a
backlog sweep. Build a lightweight inventory of open issues, discussions,
PRs including drafts and contributions, failed workflows and pending replies.
Paginate each source. Track the last complete sweep and refresh changes and
new replies between items. Reconcile a fresh full sweep before claiming the
queue is clear. Report inaccessible sources as unknown. Read the full record
for the selected problem. Avoid repeatedly reviewing the whole repository.

Choose **one** problem. Follow an explicit user selection first. Otherwise
finish the active item unless a higher priority interrupts it or it is
genuinely waiting. Save the resume point when interrupted.

1. Contain urgent privacy, security, data loss, broken installs or widespread
   regressions. Keep sensitive reports private. Reconcile failed or partial
   stable publication before promoting another batch.
2. Deliver a meaningful batch that is due. Make its first concrete blocker
   the active problem, including an existing draft fixing a supported platform.
   After that fix lands, return directly to validation of the new tip.
3. Finish owed reporter and contributor follow-up, including release fallout.
   Prioritise new evidence and unanswered users. Complete the highest-impact
   existing fix or contribution that can land. Break ties by time waiting.
   Alternate between neglected users and pending contributions when both
   queues have actionable work. Do not let consecutive reviews starve replies.
4. Resolve the next confirmed core problem, consolidate overlaps or improve a
   weak part of Jarvis using [proactive improvement](#proactive-improvement).

Group related reports under one outcome. Prefer finishing an existing PR.
Keep at most one new maintenance PR outstanding, including after it becomes
ready. Open a draft only for a necessary, uncovered change with a viable
delivery path. A parked draft still counts. A release blocker takes precedence
over starting optional work. If the limit prevents a critical fix, surface
that conflict and prepare the fix locally while awaiting a decision.

## Work through the decision

- Use [triage](../triage/SKILL.md) for issues and discussions. Read full
  bodies, logs, attachments and nested replies. Identify who actually owes a
  response. Check the report against stable and develop. Separate duplicates,
  partial mitigation, fixed pending release and verified delivery. Keep valid
  symptoms open. For stale or overlapping work identify what still matters,
  the canonical item and the evidence for closing, consolidating or retaining
  it. Apply authorised labels and closures and verify them live.
- When a user decision is the next step, **surface it now**. Recommend the
  specific action with evidence, scope and any conditions. Group related
  decisions into one short request with separately identifiable permissions,
  e.g. ready and merge a named fix, then release the resulting batch only if
  validation passes, then reply to named reporters. Include pending decisions
  from earlier passes with current evidence. Do not qualify more PRs to fill a
  batch. Execute decisions one at a time, refreshing the base after each.
  Offer scoped standing permission for recurring waits. Silence grants
  nothing. Record the request and ask again only on a material change.
- Exhaust safe work for this problem. Wait for running checks you can observe
  and act on. Diagnose failures before retrying. Follow the repository's
  test strategy for baseline failures and local cleanup. Disclose narrowed
  runs and flaky failures even after a green rerun.
  A missing permission, upstream answer or unavailable device blocks only the
  dependent action. Record what will unblock it. Unless the user restricted
  the sequence, take the next existing item you can advance. Revisit a cleared
  gate before starting more work. If repeated items end at the same gate,
  switch to work that can reach a different outcome. Avoid repeating
  unchanged reviews, probes or drafts while waiting.
- Send requested replies directly after checking recent messages and the
  live outcome. Give the shortest useful answer, workaround or specific
  missing diagnostic. Thank contributors. Check the posted text and link.
  Avoid duplicate posts. A private draft does not put a reporter on the clock.
  Follow up on every linked report even when several share one fix.

## Fix, review and land

Apply the product-fit gate in `AGENTS.md` before investing and before merging.
For substantial proposals record user benefit, fit with shared voice/chat,
simpler alternatives, privacy, latency and maintenance cost. Recommend
simplification or declining weak scope. Leave unresolved decisions explicit.

1. Read related specs and nested guidance. Before any app tests or probes follow
   [probe safety](references/probe-safety.md). Qualify isolation before broad
   runs. Never use real user stores or profiles. Physical audio requires
   explicit manual authorisation outside automated tests.
2. Reproduce the failure in a behavioural test before fixing it. Obtain
   confirmation for contract changes with a concrete spec proposal before
   implementing them. Preserve offline operation, language independence and
   a single source of truth. Keep failed memory prototypes held and their
   assertions intact.
3. Test the smallest complete solution automatically and manually. Update
   affected specs, README and `docs/llm_contexts.md` where applicable. Run
   relevant real local evals for accuracy changes. Demonstrate prompt changes
   against a failing or worse baseline. Preserve supported models, budgets
   and assertions. Mocks and warmups cannot establish live accuracy.
4. Commit completed fixes before moving on. Follow repository Conventional
   Commit rules including website exceptions. Target `develop`, keep the PR
   title and body current on every push and attach the PR to the task.
5. Run [review-pr](../review-pr/SKILL.md) privately on the selected existing
   PR and after creating one. Use [review-pr-ultra](../review-pr-ultra/SKILL.md)
   when warranted. Respect the read-only boundary for untrusted contributions.
   Resolve actionable findings in a separate repair step and re-review.
6. Verify the final head, current develop, tested merge parents and tree,
   applicable workflows, expected checks, full run conclusions, threads,
   private review, manual checks and relevant evals. Compare the live
   branch tip with the PR base independently. A stale test merge or green
   rollup alone cannot establish coverage of the current pair. Missing evidence,
   unresolved findings or a failed applicable check prevent landing. Check
   live rules for the authenticated actor. Require a separate GitHub approval
   only when the user or applicable rules require it. Use the permitted
   maintainer path without bypassing protections.
7. Within authority, mark ready, refresh checks and both refs immediately
   before squash-merging a ready PR into develop with an exact-head guard.
   On drift, reassess and requalify. Respect any grant tied to the old pair.
   End the Conventional Commit title with the PR number only. Give each
   fully resolved issue its own `Closes #NNN` body line. Mention partial fixes
   without closing them. Verify the merge, commit body and resulting develop
   SHA live. Complete promised follow-up in the requested order and revisit
   stable delivery.

## Proactive improvement

When urgent and deliverable work is covered, use evidence to pick one
neglected risk. Rotate across installation and updates, first-run setup,
listening and dictation, shared voice/chat and tool accuracy, local privacy
and resource use, then docs, dependency health and flaky CI. Use failed runs,
repeated support questions, regressions or measured cost to set priorities.
Check ownership and existing fixes first. Establish a baseline and verify
the improvement under the same conditions. Prefer deleting redundant work,
strengthening behavioural coverage or clarifying a confusing step over adding
a feature. Avoid speculative rewrites, dependency churn and busywork.

## Checkpoint and continue

Update the checkpoint after each outcome or wait. Include the release
decision, active item and next action, exact tested refs and evidence links,
pending decisions and their owners, reporter follow-up, open maintenance PR,
inventory gaps and owned process cleanup. Check for duplicate effects after
interruptions. Keep historical detail out of the next pass's working summary.

Report verified changes separately from pending work. Lead with what shipped
or what prevents it. Include merges, actual replies and issue outcomes with
links, and the highest-impact decision still needed. If another pass would
produce the same evidence, explain what new event would change it.

Continue while authorised work can advance and the user wants the loop
running. Stop when only genuine waits remain, the user stops the loop or
a requested limit is reached. Respect pauses and automatic usage resets. Never
purchase capacity or manually consume reset credits. On actual exhaustion
checkpoint and pause the associated heartbeat through the automation tool.
For scheduled wakes preserve the schedule and notification preferences.
Stay quiet on unchanged state. Use the host heartbeat format for meaningful
outcomes, failures or decisions. Do not create a schedule on invocation.
