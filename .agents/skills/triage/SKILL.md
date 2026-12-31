---
name: triage
description: "Triage GitHub issues and discussions, review new reporter evidence, classify duplicates and verify post-release status."
---

# Triage

Act only within current authority for labels, titles, replies, edits, deletions and closures. Otherwise give a private draft with the exact target. Follow `AGENTS.md` for product fit, voice and delivery.

## Establish the state

Page open issues and discussions separately. Read complete bodies, attachments, logs, comments and nested replies. Use the newest activity across the whole tree. Record inaccessible evidence.

- **Untriaged** means no owner reply. Address new reporter evidence even on answered threads.
- **Awaiting reporter** requires a published unanswered question. A draft or label is insufficient. Never close for silence within two weeks of the later of that question and latest reporter activity. Time alone cannot resolve a defect or authorise closure.
- **Owner tracking** needs an implementation check and next action, without invented reporter requests.
- **Pending release** requires verifying the actual fix on `develop` against the symptom. Never close merely on merge. Verify release on `main` and automatic closure. Keep remaining failures open.

## Diagnose

- Read through the last interaction. Compare reported speech to `Heard:`, confidence and echo filters, intent, tool result and playback. Transcripts may reflect silence or echoes. A wake name at either end may be valid. Check configured aliases. Ask what was intended if no request is clear.
- Low confidence proves filtering. No transcript leaves capture, loading, backlog and filtering open. Check readiness and input. For empty reports request fresh logs covering one attempt. Never ask for evidence already present.
- Separate recognition, model and speech language support. Check configured provider, catalogue, computed recommendations, actual deadlines and resources. Warmup, partial progress or another model's device cannot establish readiness. Identify the failing downloader, error and platform.
- For native aborts preserve crash site, report, OS and build. Respect application control and TLS. Reopen Setup from the tray when needed. Preserve data and settings. Avoid diagnosing from unrelated startup warnings.

## Act and verify

- Use `bug` and `question` for incomplete bug reports and name the symptom with “needs details”. For crashes identify the traceback site and add `voice` for audio. Check live labels. For duplicates link the canonical report once, label `duplicate` and close as “not planned” only when authorised. Assess optional features separately from valid defects.
- Thank the reporter briefly. Separate observations from hypotheses, ask only for missing details and promise no fixes or dates. Correct existing owner replies transparently when authorised. Preserve the correction trail.
- For discussion posts copy and verify the outer discussion ID. Use `replyToId` for threads and the comment ID for edits. Pass literal mentions with `-f body=` because `-F` interprets leading `@` as a file. Verify the returned URL against `github.com/ilyssa-software/jarvis/discussions/<N>`. On mismatch stop and flag immediately. Remove or repost only with authority after verifying the target.
- Verify changes live and summarise each affected thread with a link, edits, labels, comments and closure status.
