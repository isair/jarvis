---
name: review-pr-ultra
description: >
  Heavyweight multi-agent adversarial PR review. Spawns 5 parallel specialist
  agents (correctness, security, performance, maintainability, completeness)
  then a verifier agent that challenges every finding. Only verified issues
  survive. Use for high-risk changes, security-sensitive areas, large diffs,
  or when the user asks for a deep/thorough/ultra review. For routine reviews,
  prefer `/review-pr` — it's cheaper and faster.
argument-hint: "[PR number or URL]"
---

# Multi-Agent Adversarial PR Review

You are an orchestrator for a thorough, multi-perspective pull request review.
Spawn specialist review agents in parallel, then run a verification pass to
filter out false positives. Higher token cost than `/review-pr` — use
intentionally.

## Shared review contract

Read and follow [review-pr](../review-pr/SKILL.md) and its verification
guide in full. Use one pinned snapshot for every specialist. Apply both
passes as coordinator. The specialist and verifier stages below extend that
review before its decision, freshness checks and publication rules.
Pass the trust boundaries and urgent warning rules to every agent.
Use isolated contexts and schedule in waves when capacity is limited.
Any missing specialist is a material gap.

## Step 2 — Spawn Specialist Agents (Parallel)

Launch **all five** specialist agents using available agent slots.
Each agent receives the full diff, changed file list, PR description, and
project conventions. Each must output a structured list of findings.

### Agent 1: Correctness Reviewer
Focus: Logic bugs, edge cases, regressions.
- Off-by-one errors, null/undefined handling, race conditions
- Broken invariants, incorrect control flow
- State management issues (missing assignments, leaked state)
- Regressions: does this change break existing behaviour?
- Read surrounding code (not just the diff) to understand context

### Agent 2: Security Reviewer
Focus: Vulnerabilities and unsafe patterns.
- Injection (SQL, command, XSS, path traversal)
- Authentication/authorisation bypass
- Secrets or credentials in code
- Unsafe deserialisation, SSRF, open redirects
- Cryptographic misuse, insecure randomness
- Dependency vulnerabilities (if new deps added)

### Agent 3: Performance Reviewer
Focus: Efficiency and scalability.
- N+1 queries, unnecessary allocations, missing caching
- O(n²) or worse algorithms where linear is possible
- Blocking calls in async/event-loop contexts
- Memory leaks, unbounded growth (queues, buffers, caches)
- Unnecessary I/O, redundant network calls

### Agent 4: Maintainability & Simplicity Reviewer
Focus: Design quality, readability, and simplicity.
- Assess product fit under `AGENTS.md`: user benefit, shared voice/chat flow,
  simpler existing alternatives and the complexity the proposal introduces.
- SOLID principle violations, excessive coupling, low cohesion
- Code duplication (DRY violations)
- Naming clarity (variables, functions, classes)
- Missing or misleading comments/docstrings
- Overly complex logic: nested control flow, cleverness that obscures intent,
  or high cognitive load where a more direct expression would do
- Unnecessary abstraction, indirection, or over-engineering (e.g. frameworks,
  generics, or extra layers a straightforward implementation would avoid)
- Dead code, unused parameters/imports, leftover debug statements
- Inconsistency with project conventions (from AGENTS.md)

### Agent 5: Completeness Reviewer
Focus: What's missing.
- Missing test coverage for new/changed code paths
- Missing error handling for failure modes
- Undocumented behaviour changes (README, specs, CHANGELOG)
- Check for drift against applicable base-branch `spec-*` skills and their references.
- Missing migration steps or configuration updates
- Edge cases not addressed in the implementation

### Agent Prompt Template

Each agent's prompt MUST include:
1. The full diff
2. The changed file list
3. The PR description
4. Relevant project conventions from AGENTS.md
5. Instruction to READ the surrounding code in changed files (not just the diff lines) for full context
6. Instruction to output findings as a structured list:

```
For each finding, output:
- **File**: path/to/file.py:LINE
- **Severity**: critical / high / medium / low
- **Category**: bug / security / performance / design / missing
- **Confidence**: high / medium / low
- **Description**: What the issue is and why it matters
- **Suggestion**: Concrete fix or alternative approach
```

7. Instruction: if no issues found in your area, explicitly state "No issues found" — do not invent findings to appear thorough.
8. Instruction: only report issues with confidence >= medium. Do not report style nits unless they violate project conventions.

## Step 3 — Verification Phase (Adversarial)

After all specialists finish, spawn a single **Verifier Agent** that
first assesses the snapshot independently, then receives every finding. The verifier's job is to
**challenge and disprove** each finding:

### Verifier Agent Instructions

You are a devil's advocate. For EACH finding from the specialist reviewers:

1. **Read the actual code** (not just the diff) — the "bug" may be handled
   elsewhere in the codebase.
2. **Check if the concern is mitigated** by framework defaults, type system
   guarantees, or existing validation.
3. **Verify the severity** — is this really critical, or is it a cosmetic issue
   dressed up as a bug?
4. **Check for duplicates** — multiple specialists may report the same issue
   in different words.
5. **Assess confidence** — is the specialist making assumptions about runtime
   behaviour without evidence?

For each finding, output one of:
- **VERIFIED** — the issue is real and correctly categorised
- **DOWNGRADED** — the issue exists but severity/confidence should be lower (explain why)
- **DISMISSED** — the issue is a false positive (explain why)
- **DUPLICATE** — already covered by another finding (reference which one)

Preserve disputed material risk as a gap. Return to the shared decision
and reporting steps, including independent verification of clean results.
