## Product vision and scope

- Privacy first. Keep Jarvis offline-first. Accept only backends that can run fully locally, including user-configured self-hostable endpoints. Decline vendor-only cloud integrations even as opt-ins and offer a local alternative.
- Keep one voice-first conversation. Chat, accessibility, settings and visual controls should support it. Before implementation, during review and before merge, assess product fit. For features and substantial abstractions, state the user problem, how voice/chat serves it and whether simplifying the existing flow would suffice. Weigh benefit against extra UI, complexity, latency, resources, privacy and upkeep. Briefly state impact for routine fixes.
- Passing tests or clearing a backlog cannot establish fit. Simplify, consolidate or decline weak proposals before polishing them. Record open decisions. Scope review never authorises removing features, deleting data or closing valid defects.

## Implementation

- Follow applicable specification skills exactly. Get user confirmation before deviating, update affected contracts together and recheck them after corrections.
- Keep core independent of desktop and Qt. Use the same history and redaction for chat and voice. Never speak text-chat replies. Use one config resolver and one source for model catalogues and capabilities. Each LLM context declares its tier. Update `docs/llm_contexts.md` in the same PR for any call, model, timeout, limit, prompt source, gate or data-flow change.
- Tools define usage and return raw data without LLM processing. `src/jarvis/system_prompt.py` owns formatting and personality. Avoid hardcoded language patterns. For recurring small-model denials (denial-template mirroring), label injected context with the exact concept denied, e.g. “information the user has shared in prior conversations”.
- Log only key decisions with `debug_log` from `src/jarvis/debug.py`. Indent CLI output and lead meaningful lines with emojis, except in Windows `.bat` files.
- Keep controls and navigation reachable on screen. When revealing widgets, preserve minimum usable size in a scroll area (`ScrollableWizardPage` for wizards). Never grow the wizard with `adjustSize()` or fixed heights.
- When replacing all internal callers, remove obsolete signatures, shims and fallback defaults. Preserve migrations for persisted data, previous config and third-party contracts.

## Verification

- Activate micromamba `.mamba_env/` before builds, tests or running Jarvis. Frontend rendering tests need Node.js 22+ only for development.
- Start with failing tests of observable behaviour. Derive expectations from config or computations where values vary. Cover changes with appropriate unit, integration, visual and evaluation tests. Run and manually verify changes, iterating until they work.
- Import and patch `jarvis.*` or `desktop_app.*` without `src.`. Isolate all user stores, including dictation history. Keep fake transcripts in temporary storage. Use owned audio fakes. Block physical audio through pytest teardown, including caught attempts. Hardware checks require explicit manual authorisation outside pytest.
- For prompt changes, first find or write a relevant eval and demonstrate improvement against the baseline. Rerun evals after finalising any change that could affect agent accuracy.

## Delivery

- Base feature branches and all PRs on `develop`. Use Conventional Commits for commits and PR titles. Reserve `feat:` and `fix:` for CLI/desktop. Website content uses `docs:`, build/deployment `chore:`. Pages deploys only from `main`, even manually.
- Commit each completed fix or feature before moving on. Check `git log --oneline -3` before amending. Update the whole PR title and description on every push. Run `/review-pr` after opening a PR. Use `/triage` for issues and discussions. Repository skills live in `.agents/skills/`.
- Use real newlines and UTF-8 `--body-file` for multiline `gh` text. In squash titles include only the PR number as a reference. Put each `Closes #NNN` on its own body line. Verify closures after release before completing triage.
- Batch validated, user-visible stable releases. Keep fixes flowing into `develop`. Only urgent regressions, security or data loss justify another release that day. Sync `develop` with `origin/develop`, then fast-forward `main` to it (`git merge --ff-only develop` on `main`) and `git push origin main`. Never force-push a release.

## Writing

- Use British English everywhere. Never use em dashes in user-facing text and GitHub replies. Describe current behaviour in code, comments, specs and docs. Keep history and rollout notes in commits and PRs.
- Update `README.md` for user-visible changes. Prioritise privacy, quick installation, built-in tools, limitations, configuration, MCP examples and troubleshooting, in that order. Show concrete outcomes concisely. Replace redundant text, collapse long sections with `<details>` and keep implementation details in specs.

---

## Maintaining AGENTS.md and skills

- Keep only decision-changing rules in `AGENTS.md`. Put repo-specific rules above `---` and portable ones below, including when asked to remember something. Revise in place and prune stale or duplicate rules.
- Before work, read `spec-*` skills matching the task or paths. Keep behaviour contracts there. Use targeted `paths` globs and link longer references from `SKILL.md`. Link each skill folder into both `.agents/skills/` and `.claude/skills/` via one source and a relative symlink.
- Put repeatable workflows in skills. Extend an existing skill where possible. In `<name>/SKILL.md`, match YAML `name` to the folder and state purpose and triggers in `description`. State the goal, permissions and stopping conditions. Link optional detail where needed.
- Check callers and links. Preserve exceptions and approval boundaries. Test decisions with a realistic request and a similar one outside scope.

## Testing and CI

- Prove key flows with a few realistic end-to-end scenarios. Unit-test logic and edge cases they miss. Delete a test only when removing its code or after deliberately breaking the behaviour and seeing another test fail.
- Measure job and suite times before cutting tests. Parallelise or rebalance shards accordingly. If PRs run only affected tests, say so and run the full suite on the default branch.
- Fix default-branch failures first. Record known failures in-repo with owner and date. Unlisted failures block merging. Report flakes even after green reruns. Retry verified infrastructure failures separately.

## Improve what you touch

- Tidy stale docs, comments, unused imports, duplicate helpers and dead code in the touched unit. Name cleanup in the PR body. Defer wider work. Separate changes to behaviour, required checks or quality thresholds and disclose them in the PR.
- Fix flaky or failing tests. Quarantine only where allowed, naming the ticket and owner in the PR. Never skip failures caused by your change.
