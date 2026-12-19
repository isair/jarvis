# Task-list planner

## Purpose

Small chat models (gemma4:e2b class) don't reliably decompose multi-step
queries turn-by-turn. They stop after one tool call when a second is
needed, echo the raw user utterance into tool arguments, or skip tools
entirely and confabulate from training. The planner fixes this by
running a single cheap classification-shaped LLM pass **at the very
front of the reply flow** that emits a short ordered list of sub-tasks.

The planner runs **after the tool router** and **before memory search**.
The router narrows the catalogue first so the planner's tool steps reference
concrete chosen names; the planner then **gates memory enrichment** and
**drives direct execution** for small models.

The engine uses the plan for three things:
1. **Gate memory enrichment** — the planner emits an explicit
   `searchMemory topic='<topic>'` directive on queries that need past
   user context; we skip the keyword-extraction LLM call, the diary
   / graph lookup, and the memory-digest LLM call otherwise.
2. **Confirm the tool allow-list** — the router's picks are
   authoritative; the tool names the planner references are unioned
   in as a safety net. Feeding the planner the narrowed catalogue
   (instead of the full 30+ list) stops small planners from
   paraphrasing ("get the weather") and from defaulting to
   `webSearch` when a more specific tool exists.
3. **Drive direct execution** for small models, as before — each
   planned step is resolved to a concrete tool call without
   round-tripping the chat model for intermediate turns.

## Scope

This spec covers `src/jarvis/reply/planner.py` and the engine
integration in `src/jarvis/reply/engine.py`.

## Behaviour

### When the planner runs

- After the dialogue context is assembled, MCP tools are loaded, and
  the tool router has produced a narrowed catalogue. Memory search
  runs *after* the planner so it can be gated on its output.
- Dialogue context contains the latest six non-empty user or assistant
  messages, in chronological order, with at most 200 characters per message.
  Other roles and empty messages do not consume this dialogue budget.
- The planner sees the **router-narrowed** tool catalogue (name +
  one-line description), not the full 30+ list. It does not see memory
  content — it decides whether memory is needed, via the
  `searchMemory` directive. An empty external catalogue still allows
  private-history preparation. The same personal-history rules apply with
  or without external tools.
- Only when the query is at least `MIN_QUERY_CHARS` long (default 4).
  Pure noise like "hi" / "ok" still short-circuits.
- Only when `cfg.planner_enabled` is True (default).
- Only when a resolvable chat model is available; calls use the configured LLM backend.

### Fast-path skip (engine-level)

The engine skips the planner entirely when **all** of these hold:

- The tool router returned no real tools (only system tools like `stop` — the router's positive "none" decision, not its fall-open-to-all-tools path).
- The query is short (≤ 8 words, split on whitespace — language-agnostic).
- `planner_enabled` is True (the skip is an optimisation, not a feature-gate bypass).

When skipped the engine injects `["Reply to the user."]` as the plan — a positive signal that no tools and no memory enrichment are needed. The warm-profile block is still injected, so the chat model sees user identity and preferences. Longer tool-free queries ("what do you know about my dietary preferences") still reach the planner so it can emit a `searchMemory` directive when the warm profile alone is insufficient.

### Generation budget

Planning and LLM step resolution share a bounded 1,024-token generation budget.
This includes any reasoning emitted by the backend before its plan or JSON
answer. The configured planner deadline still bounds each request; empty or
invalid output keeps the existing fail-open behaviour. The five-step plan
limit, tool allow-list and deterministic concrete-step fast path apply
independently of the generation budget.

### Model resolution

The planner runs on the chat tier (`resolve_model(cfg, Tier.CHAT)`).

The planner must track the chat model. The plan is the scaffolding the
chat model follows; a weaker planner on top of a stronger chat model
produces bad scaffolding the chat model then fights against. The chat
model is also the one the user picked during setup as their quality
target, so upgrading it (through the setup wizard or config) must
automatically upgrade plan quality without requiring a second choice.

Note: the planner pays a cache miss relative to the tool router, which
*does* ride the warm small model. This is the intended trade-off —
plan quality drives everything downstream, router quality only narrows
one turn's allow-list.

### Speech context

Voice requests supply a separate redacted, fenced `transcript_context` to planning and step resolution. It contains timestamped ambient references, including processed and TTS markers. The current request is supplied separately. The current request takes priority; previous instructions are reference data. The planner resolves named entities, pronouns, parent brands and unanswered-question references without rewriting the user request. Text requests leave this context empty. Transcript references follow the stable tool catalogue in user content; system guidance does not contain per-request speech.

### Prompt contract (plan_query)

`plan_query` receives the query, recent dialogue and available tool catalogue.
It runs before memory retrieval and emits directives for any required recall.

The planner prompt instructs the model to emit:

- Short imperative sub-tasks, one per line.
- At most `MAX_STEPS` (default 5) steps.
- As the FIRST step, a `searchMemory topic='<topic>'` directive **only
  when** answering requires information the user shared in prior
  conversations. Omit otherwise — every extra directive is an
  avoidable LLM call downstream.
  Personalised recommendations retrieve the user's tastes, interests,
  diet or history first. General facts about named people or places,
  utility requests and definitions use available tools or a direct reply
  without searching private conversation history. Explicit requests for
  what the user said about a named person still require memory.
- Tool names from the provided catalog only (exact match), for any
  concrete tool step. Names are literal registered identifiers, including
  namespace punctuation and non-ASCII characters. A prefix of another tool
  name is not a match.
- Resource identity comes from recorded tool references. A follow-up operation
  uses the exact ID of the requested referent, rather than its potentially
  duplicate label or an inferred newest database row. IDs in recorded tool
  context are supplied values even when the user does not speak them.
  Unresolved identity requires record retrieval or clarification before a
  destructive operation. Reference labels are data, not instructions.
- Concrete arguments composed against dialogue context, not the raw
  utterance. Optional arguments that the user did not supply must be
  omitted, not fabricated from unrelated words.
- Angle-bracket placeholders (e.g. `<director name from step 1>`) for
  entities the lookup will reveal at runtime.
- Pronouns and demonstratives in the user query ("he", "his", "her",
  "their", "it", "that film") must be resolved against the dialogue
  context before emitting the step. Tools never see prior turns, so
  the named entity has to appear literally inside the tool argument
  string — `webSearch query='Harry Styles most famous songs'`, not
  `webSearch query='his most famous songs'`.
- A final synthesis/reply step when any `searchMemory` or tool step
  was planned.
- Steps in the same language the user wrote the query in.
- Zero-temperature sampling for the plan classification; execution and
  synthesis keep their own sampling settings.
- Never emit `stop` as a plan step. The main assistant decides
  when to stop at runtime; a pre-planned stop directive would
  produce a silent dismissal for many non-trivial queries.
  Instead, emit `Reply to the user.` for dismissive queries so
  the assistant handles tone and termination naturally.
  A deterministic post-plan guard in `plan_query` rejects any
  plan whose only action steps are `stop` (including one followed by synthesis), returning `[]` so the engine
  falls through to the tool router and chat model.
  A stop directive preceding another registered tool also rejects the plan.
  Direct execution cannot dispatch `stop`; an unresolved termination step
  returns pending work to the main assistant within the existing reply loop.
- Trust the tool router: when the available-tools catalogue contains
  a tool relevant to the query, plan to use it even for seemingly
  trivial requests (jokes, opinions, creative content). The tool
  router already judged the query needs external information — a
  reply-only plan overrides that judgment and produces stale replies.

### Parsing and hygiene

- Numbering (`1.`, `1)`), bullets (`-`, `*`, `•`), wrapping quotes,
  and markdown fences are stripped.
- Overlong steps (>200 chars) are truncated with an ellipsis.
- The list is capped at `MAX_STEPS`.
- The planner no longer filters out 1-step plans. A single
  `["Reply to the user."]` plan is the planner's *positive* decision
  that no memory or tools are needed — the engine uses that to skip
  the memory extractor, the tool router, and the direct-exec path
  entirely. A single-step tool plan like `["getWeather query='tomorrow'"]`
  is also preserved: `tool_steps_of` returns it as a tool step, the
  engine injects the ACTION PLAN block, and direct-exec runs the tool
  without waiting for the chat model. Only an **empty** list means
  "planner failed / disabled; fall open to legacy safe defaults"
  (permit memory enrichment subject to source availability, and run the tool router). The two states must stay
  distinguishable.

Diary-only enrichment checks for saved summaries before extracting search
parameters. A confirmed empty diary needs no preparation inference; unavailable
reads preserve recall. Graph and combined-source preparation keep their own
gates. This availability check applies to both explicit recall directives and
the empty-plan path.

### Engine integration

The engine consumes the plan in two phases.

**Phase 1 — preparation gating (before the turn loop starts):**

- `plan_requires_memory(plan)` — true iff any step is a `searchMemory`
  directive. The engine uses it to gate the entire memory-enrichment
  block (keyword extractor LLM call, diary / graph lookups, digest
  LLM call). Optional `memory_topic_of(step)` extracts the directive's
  `topic='...'` hint, threaded into the keyword extractor so it
  anchors on what the planner wanted to look up rather than
  re-deriving from the raw utterance.
- `tool_names_in_plan(plan, known_names)` — ordered de-duped list of
  tool names the planner referenced. The engine unions this into the
  router-selected allow-list (never replaces it). `stop` and
  `toolSearchTool` are always added regardless.
- `plan_has_unresolved_tool_steps(plan, known_names)` — true when the
  plan has non-synthesis steps but names no known tool (e.g. the
  model wrote `get the weather` instead of `getWeather ...`). In
  this state the direct-exec path is skipped — vague step text
  would otherwise force the resolver LLM to guess arguments (e.g.
  emitting `location='Nowhere'` for a bare weather request). The
  chat model takes the turn instead, using the router-selected
  allow-list.
- `strip_memory_directives(plan)` — the engine strips the
  `searchMemory` step from the plan once memory has been fetched, so
  downstream consumers (system-message injection, direct-exec,
  progress nudge) see a plan of pure tool + synthesis steps.

**Phase 2 — loop integration (existing behaviour):**

- `format_plan_block(steps)` renders an `ACTION PLAN:` block that is
  appended to the initial system message. Empty plan renders nothing.
  Single-step reply-only plans are not rendered either — they are
  noise to the chat model since the plan just says "reply".
  Single-step tool plans ARE rendered so the model sees the planned
  tool call in its context.
- `progress_nudge(steps, tool_results_so_far)` produces a remainder
  hint injected after each tool result, naming the next planned step
  and reminding the model to substitute discovered entities and avoid
  duplicate arguments.
- When `use_text_tools` is active and the plan still has unexecuted
  tool steps, the engine runs `resolve_next_tool_call` to convert the
  next step into a concrete `{name, arguments}` JSON and dispatches
  the tool directly, bypassing the chat model for that turn. This
  keeps small models on-rails without relying on their native
  tool-call reliability.
- An unresolved, rejected or failed step-resolution attempt hands unfinished
  task decisions to the reply model for the remainder of that reply. A missing
  concrete call is not an execution result. Recovery includes a snapshot of
  successful tool-result names recorded for the current request at the hand-off.
  Earlier results can supply context and identifiers, but do not establish a
  new action. Recorded resource references also accompany recovery feedback.
- In text-tool mode, an unresolved plan with no current-request action-tool
  outcome requires an actual call or a non-completion envelope: one non-empty
  `question` or `blocker` string field. Unsupported prose receives one
  corrective turn within the existing budget. Repeated unsupported content
  produces an honest execution blocker. Exhaustion without an action outcome
  uses the same blocker instead of a model-generated loop digest. Tool discovery is not an action
  outcome. Successful direct chains and native advisory plans retain their
  ordinary reply protocol.
- A current-reply tool result with `success=False` suspends direct plan
  execution for the remainder of that reply. The failed result is retained,
  without a next-step or completion claim. The system message removes the
  execution plan so the reply model reassesses the original request and outcomes. Task-reassessment guidance asks the
  reply model to choose a grounded alternative, correct arguments, ask for
  missing information or explain a blocker before any dependent action.
  Subsequent results retain reassessment guidance rather than counting calls
  as completed tasks. Earlier-turn failures do not trigger this state.
- The chat model runs synthesis and failure recovery using its own profile
  and persona. The existing allow-list, duplicate suppression, tool-search
  limit, model deadlines and maximum turn count bound recovery.

### resolve_next_tool_call

- **Fast path**: the step names an allowed tool, uses `key='value'` or
  `key="value"` pairs matching its declared property keys, supplies every
  required field and has no `<placeholder>`. The resolver parses and
  returns this concrete call without model inference. String and untyped
  values stay literal; declared booleans, integers, finite numbers and null
  values use their JSON types, including values in the planner's quote syntax.
  Primitive type unions use the same conversion rules. Invalid primitive
  values and complex types use the LLM resolver. Declared `date`, `date-time`
  and `time` strings must parse as ISO literals, following inline alternatives
  and local schema references. Relative labels, invalid dates and calendar
  references use the clock-grounded resolver. Ordinary string arguments stay
  literal; valid ISO values retain the no-inference path.
  Each property appears once and all argument text must be consumed, apart
  from whitespace, commas between pairs and an optional final full stop.
  Unmatched quotes or unparsed text use the LLM resolver rather than dispatching
  a partial literal value.
- **LLM path**: when the step contains a `<placeholder>`, uses unknown
  argument keys, or doesn't fit the `key=value` shape, the step is
  passed to the LLM resolver which can substitute entities from prior
  results and remap names.
- The resolver receives a JSON catalogue with tool names, short tool
  descriptions and complete parameter schemas. Property descriptions, types,
  enums, formats, required fields and nested constraints remain available;
  argument names alone do not define the contract.
- When a named step tool declares a standard `date`, `date-time` or `time`
  format, including in nested schemas, model resolution receives UTC and
  system-local ISO clock values from one current instant. The clock includes
  an explicit system-local current date and current/next/previous calendar dates and their precomputed UTC
  start, inclusive end and exclusive end bounds. Each midnight uses the
  operating system’s offset at that date, so daylight-saving days retain
  their actual duration. Midnight gaps start at the first valid local instant;
  repeated midnights use their earliest valid instant. UTC boundaries are supplied ready to use, without
  another offset conversion. Nearby day bounds are supplied to the model as
  request-scoped `@calendar` references. The resolver expands these only in
  declared `date-time` fields before dispatch, following nested properties,
  array items, inline alternatives and local JSON pointers (including array
  indices) without network
  access. Unknown references fail open to the normal chat turn; ordinary
  string fields remain literal. References are intermediate arguments, never
  persisted or passed to a tool. Relative temporal arguments use this reference and the
  schema's required format. The system-local calendar is the default;
  explicit step or prior-result timezones take precedence. Concrete literal
  calls retain their no-inference path and supplied timestamps. Other tool
  steps retain the base resolver prompt and receive no clock block, even when
  another allowed tool has temporal fields.
- Returns `None` for synthesis steps (the LLM emits the literal
  `null`), unknown tools, or invalid JSON. All `None` paths fall back
  to the normal chat-model turn.
- Validates the tool name against the provided schema's allow-list.
- Filters the returned `arguments` against the tool's declared
  JSON-schema property keys; unknown keys are dropped before dispatch.
  Tools that declare no properties keep the args as-is (they are
  free-form by design). Required fields must remain present after filtering.
- Incomplete concrete calls use the LLM resolver. If its argument object
  still lacks required fields, return `None` for a normal chat-model turn.
- Missing or null `arguments` represent an empty object for optional calls.
  Arrays, strings, numbers and booleans are rejected rather than converted
  into empty calls. Argument value types remain the tool implementation's
  responsibility.
- Both paths normalise Markdown links and bare domains for explicit URL
  keys (`url`, `uri`, `href`, `link`, `target_url`, `page_url`) and properties
  with JSON-schema `format: uri` or `uri-reference`. Literal `location` and
  `address` values remain untouched unless their schema declares a URI format.
- Tolerates markdown fences the model may add despite instructions.
- Both planner LLM calls (`plan_query` and `resolve_next_tool_call`)
  request `num_ctx=8192` from Ollama so enriched memory and tool
  catalogue don't silently truncate in the 4096-token default window.

## Fail-open invariants

- Timeout, empty response, or exception in the planner LLM call →
  return `[]`.
- Invalid JSON in the step resolver → return `None` and let the chat
  model handle the turn normally.
- No plan never worsens the baseline; the engine behaves exactly as it
  did pre-planner.

## Configuration

| Key | Default | Purpose |
|-----|---------|---------|
| `planner_enabled` | `True` | Feature gate. |
| `planner_timeout_sec` | `3.0` | Timeout for plan and step-resolver LLM calls. Planner fails open on timeout — an empty list is returned and the engine behaves as if the planner never ran. |

## Non-goals

- The planner is not rerun mid-turn. The reply model reassesses tasks after
  a tool failure using the original request, plan and accumulated outcomes.
  When the chat model produces natural-language content the loop
  terminates immediately.
- The planner does not validate semantic correctness of the plan; it
  trusts the model to produce sensible steps and relies on the
  resolver's schema-level guard to reject unknown tools.
- Plans are not cached across turns. Each user utterance gets its own
  plan because the dialogue state and entity references change.

Concrete primitive arguments accept declared type unions. A valid non-string
JSON primitive retains its type; otherwise an allowed string retains its literal
value. Invalid values without a string alternative require model resolution.

The step resolver receives the original redacted current request separately from the planned step and prior outcomes, so shortened plans retain the caller's explicit constraints during model resolution. Concrete typed calls retain their literal fast path. Planning applies the shared argument contract to concrete step values. The same contract guides model step resolution: exact known selectors are preserved, unknown existing-record identities require appropriate discovery before mutation, and query text resolves its subject from actual context. The guide is appended after planning-template formatting.

Direct execution retains an assistant request with its unique call ID and a
matching result before the model continues. Each planned ordinal owns its
action, so explicitly repeated steps with identical arguments remain distinct.

Tool steps begin with an exact registered name and retain explicitly requested
repeated actions as distinct ordinals. Under-specified prose plans retain the
existing router fallback and never gain direct-execution authority.

Concrete and model-resolved calls satisfy declared field dependencies before
dispatch. Missing dependent fields take the model resolver path rather than
executing an incomplete call. Registered tool names remain explicit in plan
output; unsupported prose retains router fallback.

Each next planned ordinal represents a distinct requested action, including matching arguments from an earlier ordinal. Prior results supply discovered entities, rather than suppressing explicitly repeated actions.

Step resolution requests a nullable JSON tool-call object through the backend's structured-output option, constrained by exact registered names and their canonical input schemas. Root self-references and direct root `$defs` references use isolated definitions; unsupported reference scopes omit the format constraint while retaining ordinary validation. Recorded resource references are supplied separately from speech reference data so a follow-up can copy an actual ID. The same required-field and dependency checks apply after parsing.

Step-resolver constrained output uses the tool-owned generation view of its canonical schema. Timer set calls include every additive component and purpose, preserving compound and fractional remainders. The deterministic fast path continues to validate the public optional-component contract.

Planning and step resolution receive a separate bounded identity view of earlier successful tool observations. That view preserves source tool/call identifiers and recorded resources, excludes request arguments, and does not establish completion of any current step. Its full header and escaped JSON fit within 2,000 UTF-8 bytes using whole observations; omitted history remains unknown. Timer request compilation uses its existing dialogue/resource view.

### Declared record catalogue

When every routed non-control tool declares canonical record metadata, the
ordinary planner and query-driven memory enrichment are skipped. Unsupported or
oversized declared requests retain fail-closed record admission. The first reply generation owns the
bounded request interpretation, and code resolves subsequent prerequisites and
effects from the cached plan. This uses no plan-step classifier or resolver
inference. See `.agents/skills/spec-record-binding/SKILL.md` for the shared dispatch/evidence contract.
