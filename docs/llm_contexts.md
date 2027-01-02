# LLM Contexts Map

## Shared Ollama window

All Jarvis inference for FAST and CHAT defaults to `CHAT_CONTEXT_TOKENS`
(8,192 tokens), including direct and streaming calls, structured chat and
warmup. Place extraction, missing-input recovery and verification, tool and
memory digests, nutrition and background graph work share that window.
A smaller helper request can otherwise force Ollama to reload the same
model twice in a single reply. An explicit context override applies to
one request only. Generation caps, input byte limits and deadlines are
independent. Embeddings use their own endpoint. OpenAI-compatible
providers receive no Ollama window setting.

Optional local skills (`skills_enabled`, false by default) use the existing reply and
coverage contexts. A reply-owned local lexical index searches
configured `skills_paths` and enabled individual `installed_skills` (local package
directories or built-in catalogue entries) and places at most five metadata matches in the
reply system prompt. All metadata disclosure is capped at 4 KiB per reply,
independent of the number of installed skills. Desktop plugin installation
registers individual skills through this same path. Only separately approved
MCP configurations enter normal tool discovery. The manifest itself stays
out of model input. `searchSkills` supports refined
queries; `readSkill` loads complete instructions or relative UTF-8 references
into that reply's tool results (12 KiB per file, 16 KiB aggregate JSON payload).
These files are subordinate to user intent, privacy and existing tool authority.
The bundled meeting brief guides the model to summarise notes in the request
directly and ask for missing notes. The travel example asks for a checklist
from the supplied itinerary without further tool use. These instructions
leave the configured tool permissions unchanged.
Skill results bypass tool-result digestion. Duplicate reads return acknowledgements
without repeating instruction bodies. Skill requests/results
are excluded from tool carryover; the index and guidance expire with the reply.
Native assistant prose and reasoning in a skill-using reply's tool carryover are
removed. Skill preparation does not establish action-completion evidence.
The router and planner see two optional tool definitions, never the installed
skill catalogue. Both tools are always exposed to enabled reply loops, and
absent from disabled routing. Models, deadlines and turn limits are unchanged.

In the text tool protocol, a successful `readSkill` result can trigger a
single-question reference check before delivery if the reply has loaded
a package from disk. Bundled skills have no reference files, so a reply using
only bundled skills skips this check. Compound questions retain their own
coverage checks. The reference check uses the same per-reply limit and current
scoped schemas, request and observed results. A single-question skill check
can propose only an already-allowed `readSkill` call. Skill schemas and results do
not enter the declared-record compiler's admission or completion evidence.

Every distinct LLM call in Jarvis, what feeds it, what consumes it, and how it is gated. This is the reference for optimising the app's main bottleneck (LLM latency). Keep it in sync with the code — see the note at the bottom.

**Configuration source.** Runtime settings and desktop configuration share [`get_config_path()`](../src/jarvis/config.py). An explicit `JARVIS_CONFIG_PATH` applies to settings and wizard writes as well as runtime loading. Model tiers, prompts, deadlines and context gates resolve from that selected configuration.

**Background task admission.** `background_tasks_enabled` defaults to false.
Disabled daemon runs do not allocate a task manager or replay task history, and
submissions cannot enter the reply engine. Enabling the feature preserves the
configured models and prompts; the switch does not add a model context.

**Cooperative task cancellation.** Task requests wait for the shared conversation
before entering the reply engine. Cancellation or shutdown during that wait
prevents entry, including preparation and model calls. A caller-owned cancellation event gates
preparation as well as the reply loop. After MCP discovery, routing, planning,
profile loading, memory extraction, diary/graph retrieval and memory digest,
cancellation stops later model/resource work. Returned router and extractor
results are checked before conversation-cache publication. Cache misses recheck
cancellation before starting routing/extraction inference. In-flight calls
finish under their existing deadlines; no new timeout, model or prompt is
introduced. Tool dispatch forwards the event into cooperative tool contexts, including
bounded document refresh and ranking. Text chat owns a separate event for the Stop button. Voice uses capture generation checks.

**Shutdown admission and ownership.** Text submissions recheck shutdown after
acquiring the shared query lock. Already admitted requests retain their
existing inference and tool deadlines. Every exit drains background tasks and
takes the query lock before closing the database. Only a daemon that enters
the event loop requests a final diary update under that lock. Smoke checks
and failed starts skip the update. The five-second warning
is a diagnostic grace period, not a resource-release deadline. Chat Stop
continues to drop delivery after its in-flight reply returns.

**Evaluation replay.** [Query/context comparison](query_context_comparison.md)
runs synthetic directed speech through the intent judge, router, planner and
reply contexts. Its `raw_context` arm uses production `SpeechContext` transport;
`rewrite` runs the frozen full-context rewrite baseline and
passes its generated query, while `raw_only` omits ambient context. The replay
uses isolated Settings, fresh memory and synthetic tool results. Its request
profile fixes temperature at zero, controls the reasoning template uniformly,
retains output caps and records explicit timeout overrides. The rewrite
control is evaluation-only; raw-context data flow matches the reply path.

> **Backend abstraction.** Every context below routes through [`jarvis.llm`](../src/jarvis/llm/factory.py) via `get_llm_backend(cfg)` / `get_embedding_backend(cfg)`. Picking `llm_provider: openai_compatible` swaps the wire shape end-to-end without touching call sites. The active chat model is read directly from `cfg.llm_chat_model` (the `Settings` field that always carries the resolved value, populated by config-load from `ollama_chat_model` when the provider-aware key is left empty).

**Ollama reasoning controls.** Across direct, streaming and agentic chat contexts, canonical GPT-OSS models receive `think: "low"` for a false thinking flag and `think: "high"` for a true flag. Explicit named `think` overrides are preserved. GPT-OSS reasoning cannot be switched off. Other models retain their boolean controls; context prompts, tiers, deadlines and token caps are unchanged by this translation.

---

## TextEdit navigation

A configured `textedit_find_phrase` reserves matching foreground voice and
chat requests before browser discovery and front-window classification.
[Document navigation](../src/jarvis/reply/document_navigation.py) matches
the literal request locally. A miss, interruption or native error cannot
delegate the search to a tool or model. The document stays outside all
model contexts. The result uses the desktop display-only path.

## Front-window questions

[Foreground admission](../src/jarvis/reply/engine.py) comes only from chat
and listener dispatch. With an absolute `localdive_path` and a loopback
model endpoint, [desktop routing](../src/jarvis/reply/desktop_awareness.py)
sends the current redacted request alone to FAST, before ordinary routing.
An attached browser session bypasses Localdive classification and control reads.
Empty requests and requests over 1,000 characters bypass the feature.
This classification uses a JSON schema, temperature zero, thinking off,
24 output tokens and the lower of eight seconds and the tool timeout.
Only a complete, single-field inspection decision allows a read. Duplicate
fields and responses marked unfinished or truncated cannot authorise access. The same decision distinguishes
general inspection from questions about tab selection, checked controls
and combo box expansion. Desktop actions return a
local refusal. Other decisions and classification failures leave the
ordinary reply path in control. Chat allows three seconds to change focus.
Both inference steps use the shared model transport with redirects disabled.
Before reading controls and before sending them to CHAT, Jarvis rechecks
daemon shutdown, voice capture validity or chat cancellation as applicable.
A desktop question emits a display-only chat event. The visible exchange
has no entry in dialogue memory and takes no rewind position. The same
applies to text requests cancelled before storage. If Stop arrives after
storage, chat suppresses the reply but retains the stored rewind position.

[Localdive](../src/jarvis/tools/external/localdive.py) requests only
`controls({})` over a dedicated stdio MCP connection, outside the model's
catalogue. The call timeout is eight seconds after setup. The worker idles out
after 15 seconds. Flat visible controls retain only redacted labels (120
characters), selected roles and boolean states. Missing or non-boolean
selection on tabs, checked state on checkboxes, radios and switches, and
expansion on combo boxes are marked `unknown`. The list is bounded by 48
controls and 5,000 encoded bytes. Empty or failed observations return local guidance.
If no control of the relevant type reports the requested state, Jarvis
answers locally that it cannot tell and skips CHAT.

[Desktop reply](../src/jarvis/reply/desktop_awareness.py) sends the redacted
question, list and partial flag as untrusted JSON to one
direct CHAT call. The prompt restricts answers to descriptions and treats
missing states as unknown. Keyboard focus and availability do not establish
selection or check marks. Piper and Chatterbox use English speech. Thinking is off,
temperature is zero, output is capped at 256 tokens and the timeout is
the lower of 30 seconds and the configured chat timeout. The shared Ollama
window applies. Redirects are refused. The reply (up to 1,200 characters)
returns to the usual voice or text delivery path. This turn bypasses the
planner, tool loop, enrichment, history writes and diary. No control snapshot
is reused between requests.

## 1. Main Reply Loop (agentic messages loop)

Task requests and text chat can supply a cooperative cancellation event. Entry and loop checks
skip further work; checks after plan-step resolution and model responses prevent
new tool actions, and a native-protocol failure cannot start fallback inference
after cancellation. Current inference/tool calls finish under their configured
deadlines. Cancellation suppresses final output and dialogue writes, including empty or
failed max-turn digests. Desktop task requests run without TTS and use redacted,
caller-owned delivery. Models, prompts and token budgets use their configured values. Voice uses capture generation checks.

- **File**: [src/jarvis/reply/engine.py](../src/jarvis/reply/engine.py) — `reply()` and the loop at ~lines 1370-1650; native tool-call path in `chat_with_messages()` (~1424, 1455).
- **Trigger**: requests that continue past foreground desktop routing. Runs within `agentic_max_turns` (default 8) reply slots. Native tool batches execute serially, with one slot per request and matching identifiers on every request/outcome. A batch exceeding the remaining slots receives explicit failed outcomes without execution. The allow-list is fixed for each batch; discovery exposes tools for subsequent model turns. Cancellation and stop prevent later queued actions; a valid stop still dismisses an oversized batch.
- **Model / gating**: `cfg.llm_chat_model` via `get_llm_backend(cfg)`. Ollama defaults to E4B chat; setup budgets chat and fast together after embedding and Whisper overhead from the shared desktop model catalogue, preserving explicit saved choices. Larger chat recommendations retain room for E2B fast. Not optional. No size branching on the loop itself — size branching affects the digests around it.
- **Inputs**:
  - Redacted user query. Shared structural scrubbing masks URI user information credentials while retaining the endpoint host, port and path.
  - Recent dialogue (last 5 minutes), including in-loop tool-call + tool-role messages from prior replies within the active conversation (tool carryover, `DialogueMemory.record_tool_turn` / `get_recent_turns_with_tools` in [src/jarvis/memory/conversation.py](../src/jarvis/memory/conversation.py); per-prompt cap via `cfg.tool_carryover_max_turns` / `tool_carryover_per_entry_chars`; storage cap `_tool_turns_max_storage = 16`; cleared on `stop` signal AND on new-conversation entry; UNTRUSTED WEB EXTRACT fence markers preserved on truncation; both `content` and `tool_calls[*].function.arguments` scrubbed on write). Recognised textual tool requests carry canonical assistant call metadata alongside their outcomes, preserving request arguments and the matching `tool_call_id` on native-role and tagged text outcomes in follow-up history. Rejected and capped outcomes retain failure metadata; repeated-call feedback retains the original outcome without executing again. Feedback does not advance executed-task progress or supply evidence of a new action.
  - A separate bounded recorded resource data block survives result prose truncation. Recorded resource carryover gates reply guidance on exact IDs and executing the current follow-up action before claiming completion. Earlier results establish identity, not completion of the latest request.
  - Unified system prompt from [src/jarvis/system_prompt.py](../src/jarvis/system_prompt.py) + ASR note + tool-protocol guidance
  - **Warm profile block** (query-agnostic User + Directives excerpt from the knowledge graph, composed by `build_warm_profile()` / `format_warm_profile_block()` in [src/jarvis/memory/graph_ops.py](../src/jarvis/memory/graph_ops.py) at Step 3.5 of `reply()`; no LLM call, pure SQLite read; injected unconditionally so personalisation is the default; result cached in `DialogueMemory._hot_cache` under `DialogueMemory.WARM_PROFILE_CACHE_KEY` with its database path and persisted warm-profile revision. Each turn checks that signature before reuse. When revision metadata is absent, the reader discards any prior cache and rebuilds from existing nodes without caching or schema writes. SQLite triggers track User/Directives inserts, deletes and content/parent edits, including external writes and moves into/out of those branches. World-only writes and access-only touches preserve the signature. Profile reads use one read-only transaction for the revision and traversal, without schema/bootstrap writes. Node text streams through bounded decoded chunks, child ordering reads identifiers without note payloads, and exhausted output budgets stop descendant reads. Unicode, whitespace and truncation produce the same profile text. Temporary stores are closed after the check/load; unavailable rebuilds do not supply stale cached data. `stop`, new-conversation entry and in-process User/Directives mutation listeners also invalidate the cache)
  - Query-driven graph recall attempts access-score updates without waiting for another writer. Saved facts remain available when optional tracking writes fail; actual graph-read errors retain their normal failure behaviour. Scoped connection ownership closes its store after retrieval, skipped searches and errors.
  - Digested memory enrichment (optional, see #4)
  - Failed-task continuation: raw narrowed router names intersect previous failed-tool flags before carry-over exposure. Without a successful current action result, final prose is withheld; its undelivered draft is removed and one execution-status feedback turn requests a grounded call or explicit clarification/blocker. This applies to native/text protocols and empty-plan fallback, excludes stop/discovery receipts, and stays within the existing reply budget and model/deadline settings. Planned conversation dismissal cannot dispatch directly; unresolved termination returns pending work to this loop. No additional inference context is created.
  - Request-scoped `SpeechContext`: immutable ambient transcript snapshot captured before the shared query lock, with segment timing, TTS overlap, processed markers and last assistant speech. Redacted and fenced as reference data, never persisted as ambient dialogue. The original recognised speech is the current user message.
  - Time + location context includes the selected local clock and ISO dates labelled `Today` and `Tomorrow` derived from that same clock. Calendar guidance requires saved event dates to match the requested calendar date. Current dates do not supply a missing historical statement date. This context is computed once per reply and placed at the END of the system message's dynamic region — never the head — so every in-loop call sends a byte-identical system message and the server's KV/prefix cache can reuse the whole prompt head; in text-tools mode it sits just before the tool-call syntax guidance so the instruction block stays final.
  - Text tool-call syntax (`_text_tool_call_guidance` in `engine.py`) prefers argument objects without double encoding, using declared tool input fields in concrete examples. Undecodable argument objects produce correction feedback and no execution, within the existing turn budget; valid JSON-encoded objects remain accepted.
  - Tool schema: native via `generate_tools_json_schema()` ([src/jarvis/tools/registry.py](../src/jarvis/tools/registry.py)) or text fallback via `_text_tool_call_guidance()` ([engine.py](../src/jarvis/reply/engine.py))
  - Model-size tool constraints (`model_variants.py`) preserve explicitly supplied arguments ahead of profile/current-context defaults; optional default inputs are preferably resolved by the tool, and supplied values must be grounded in the request or known context. Defaults supply inputs, not fresh tool results. Main replies, argument-bearing plans, step resolution and coverage recovery share `prompts/tool_arguments.py`: exact supplied or observed identifiers stay literal, unknown existing-record identity requires discovery before mutation, filesystem paths preserve supplied notation without translated descriptive words, and free-form queries resolve their subject. Shared argument guidance preserves literal names and identifiers, including multiword names, while resolving free-form search/query intent from dialogue; surrounding category/action prose does not expand an identifier. Selection covers only requested action targets; preservation constraints exclude items from those targets, and a whole-collection operation cannot satisfy a request restricted to named items. Coverage constrains the existing single inference with the canonical scoped tool schemas plus a completion alternative, enforces required fields and triggered dependencies, and retains its 512-token, 8,192-context and 20-second/configured caps. Unsupported schema scopes retain unconstrained generation.
  - Weather tool description/schema (`weather.py`) require an explicitly named place in `location`, ahead of detected or remembered user location. Without a named place, empty arguments let the tool resolve location before clarification; date/time phrases are excluded from place arguments.
  - Weather retries with an omitted, empty or whitespace-only location share the recorded outcome within a reply. Named locations retain their own identities. Each new user request can fetch current data.
  - Weather results supply the service-local observation timestamp/timezone and computed weekdays beside each ISO daily date, so the reply model receives calendar labels with the recorded readings.
  - Web search result titles and destinations come from structural result anchors, preserving short multilingual titles and excluding navigation. Redirect destinations are decoded once; fetched content retains the untrusted-data fence. The single DDG HTML request uses a matched local Chrome TLS/HTTP profile with a 512 KiB decoded-byte cap and the remaining chain deadline (maximum 10 seconds); overflow is discarded before parsing. No browser profile, cookies or JavaScript is imported.
  - Web search arguments express the subject and requested aspect as a compact topic while retaining names, dates and constraints. Wikipedia receives the same query. A multi-term full-text match can return a section instead of a lead. The title and up to 1,200 characters of article text are untrusted evidence, with no extra model call.
  - After an empty Wikipedia full-text search, three or more distinct content terms allow one relaxed search per language within the same deadline. It returns up to three plain-text introductions in one request. In search order, a title must share a term and the introduction at least two distinct terms with the query. The title and extract enter the untrusted fence together. The reply uses supported facts and identifies missing details.
  - Search-result page extraction validates public destinations at each redirect. Direct connections dial validated numeric addresses while retaining HTTP Host and TLS identity. Configured proxies retain control of onward DNS and routing; Requests origin/proxy authentication and certificate settings are preserved. Supplied-URL fetching retains local/intranet access and Requests proxy/authentication behaviour.
  - Tool results from prior turns (raw or digested, see #5). `fetchWebPage` streams decoded content through a local HTML target parser, skipping scripts and styles without constructing a DOM or a whole-response Python buffer; native token buffers remain bounded by decoded input. A 32 MiB decoded-download cap and between-chunk deadline bound reading; the text excerpt and whole reply are bounded separately. Available content carries an explicit partial-page label when a limit is reached, and no readable content yields a failure.
- **Empty-response recovery**: a valid blank assistant message without a tool call or thinking receives `_EMPTY_REPLY_RECOVERY_HINT` and one corrective model turn per reply, inside `agentic_max_turns`. Unavailable/malformed provider envelopes and a second blank output do not gain further attempts. Existing model resolution, deadlines, tool permissions and limits apply.
- **Repeated tools**: distinct arguments can invoke the same tool within the configured turn budget. Recent exact name/argument signatures suppress repeated execution for success and error-only outcomes; prior-turn results do not impose a name-based cap. The independent `toolSearchTool` limit remains.
- **Unfinished-plan recovery**: unresolved/rejected/failed step resolution or a current-reply structured tool failure suspends direct plan execution. This context receives the original user request, accumulated outcomes, a hand-off snapshot of successful tool-result names from the current request, and task-reassessment guidance (`_PLAN_RECOVERY_HINT` in `engine.py`). The system-message execution plan is removed during recovery; later result guidance replaces count-based progress. Recorded resource references accompany recovery feedback. If text-tool recovery has no current-request action-tool outcome, recovery guidance declares the non-completion `question`/`blocker` envelope; a valid envelope is accepted; unsupported prose receives one corrective turn (`_UNEXECUTED_ACTION_HINT`) before an honest fallback. Discovery alone is not execution evidence. Budget exhaustion in this no-action state returns the blocker without a loop-digest call. Recovery uses the existing allow-list, duplicate suppression, tool-search limits, model deadlines and turn budget; earlier-turn failures do not trigger this state.
- **Direct-response completeness**: Both provider backends reject explicit generation-limit and unfinished completion metadata with `None`. Classification, planning, memory and rewrite callers apply their existing fallback instead of consuming a partial answer. Missing completion metadata remains supported. Raw chat and streaming delivery are unchanged.
- **Saved reasoning switches**: Runtime Settings loads `llm_thinking_enabled`, `intent_judge_thinking_enabled` and `dictation_thinking_enabled` independently from configuration. All default to disabled. Existing provider-specific reasoning support and each context's time and generation limits apply.
- **Local transport privacy**: Both provider backends bypass ambient proxies and `.netrc` for loopback endpoints through response-scoped HTTP sessions. Explicit authentication and HTTPS certificate trust remain available. Remote endpoints retain Requests environment settings.
- **Transport boundary**: OpenAI-compatible requests encode arguments in copied outbound tool-call rows. Caller-owned history and decoded responses retain their canonical values, including on transport failures.
- **Output**: OpenAI-style `{content, tool_calls, thinking}`. Consumed by the tool orchestrator and TTS pipeline. Completed natural-language content passes through spoken rendering (#17) when English speech delivery is selected.
- **Speech playback**: Listener echo references begin at actual local playback with preprocessed text and exact audio duration, including error feedback and announcements. Queued or synthesising speech does not replace that reference. Matching termination records the echo tail; stale termination cannot finish a newer playback. Voice-query thinking and playback activity release only their current ownership. Configured cancellation captured during current synthesis remains available through preparation timing without creating playback or model engagement.
- **Speech termination**: Local speech workers separate successful playback completion from terminal resource cleanup. Only successful completion can activate the conversational follow-up window. Rejected, failed, cancelled and interrupted requests release their ownership without creating follow-up engagement.
- **Reply delivery context**: `spoken_output` declares caller-owned speech; an enabled engine-owned TTS instance also selects spoken delivery. The snapshot gates `ENGLISH_SPEECH_REPLY_GUIDANCE` versus `SILENT_REPLY_GUIDANCE` from `system_prompt.py`. The main reply model uses the English output policy for spoken Piper/Chatterbox delivery. The max-turn digest has its own request-language contract. Silent text/tasks follow the current user request's language. Guidance shares the memoised clock/location insertion point before final tool-call syntax, remains stable across in-loop calls and is reinserted once when the system message is rebuilt.
- **Limits**: `num_ctx: 8192` (explicit). Timeout `llm_chat_timeout_sec` (45s). Auto-fallback from native to text tool-calls on HTTP 400 (`ToolsNotSupportedError`), sticky for the session. Risk: `fetch_web_page` truncates at 50,000 chars (~37k tokens) — mitigated for SMALL models by tool-result digest (#5) which compresses the payload before it enters the messages history. LARGE models receive the raw payload and may silently see a truncated context.
- **Compound fallback guidance**: When no plan exists, conjunction-derived request parts are advisory. Text-mode tool results retain every part for comparison with all available results, without deriving completion from call counts. One result may cover multiple outcomes or satisfy a constraint. Text syntax and small-model result guidance require available tools to obtain missing requested evidence before answering, rather than offering to continue. Dependent requests use discovered facts as inputs to further calls; omission from one result does not establish tool unavailability. Actions require execution and confirmation before completion claims. Completed actions are not repeated and failed actions are not assumed successful.
- **Persistent MCP lifecycle**: tool discovery and invocation share per-server sessions. Chat admission verifies the database, settings and conversation still belong to the same daemon session under the query lock. Shutdown and failed starts retire the catalogue and saved refresh configuration after active requests drain. Startup and replacement serialise for that server while other ready servers remain available. Pending setup stays owned through cleanup; a stale failure cannot retire a newer session.
- **Queued TTS tails**: Post-playback hot-window transcripts pass the shared deterministic echo and mixed-speech salvage policy before intent inference, including captures made during TTS and active thinking cues. Captured TTS identity prevents matching against a different playback; active-playback controls retain their priority. Literal word comparison canonicalises internal straight/curly apostrophes between Unicode letters or marks, retaining word distinctions while ignoring surrounding quotes and numeric grouping apostrophes. The comparison is shared with prefix cleanup. Pure echo does not invoke the judge, start a cue or extend the follow-up deadline.
- **Voice entry**: Captures reach recognition only when at least one native audio frame meets `voice_min_energy`; accepted captures retain softer speech and pre-roll. FIFO transcription results are processed serially on the listener thread. Accepted query collection carries text and the latest accepted segment’s detected language in one immutable snapshot. Rejected recognition, TTS echo, interruption-only controls and rejected intent decisions cannot replace that locale. Unknown accepted language records `None`; dispatch passes the captured language explicitly through the shared query lock. VAD and utterance assembly run on a separate worker, so this context does not block microphone-frame consumption. Voice dispatch checks its capture generation before and after waiting for the shared query lock. Independent user and dictation pause reasons invalidate queued or in-flight voice work; resume clears rolling transcript, query collection and hot-window context before fresh input. Collection timeout dispatch retains its input generation; invalidated speech completion cannot reopen a follow-up window. Shutdown or a capture pause suppresses speech from a reply that finishes afterwards; an in-flight reply retains its existing model deadline. Text chat remains available while voice is paused.
- **Text-chat entry**: The desktop [`ChatWindow`](../src/desktop_app/chat_window.py) submits via `jarvis.daemon.submit_text_query`, which calls this same context on a worker thread with `tts=None` and `language=None` (no Whisper-detected language for typed input). Voice and text share the global `DialogueMemory` so they are one conversation. The worker supplies a per-query cancellation event controlled by the chat Stop button. Desktop replies bypass planning, enrichment and digests. Text chat never speaks; the reply is returned to the UI via callbacks (bundled) or `__CHAT__:` IPC events (subprocess).

Text tool-call prompts receive the complete canonical input schemas from
`generate_tools_description`, shared with native function definitions. Parameter
semantics and constraints remain available for built-in and selected MCP tools.
Existing reply contexts retain their configured models, deadlines and generation
limits.

## 2. Intent Judge

- **File**: [src/jarvis/listening/intent_judge.py](../src/jarvis/listening/intent_judge.py) — `IntentJudge.evaluate()`.
- **Trigger**: on a speech segment *only if* there is an engagement signal (wake word detected, hot-window active, or TTS playing). Pure ambient speech skips it. Hot-window echo gating uses exact contiguous Unicode-token matches when either the utterance or TTS reference is short, and fuzzy matching when both are longer, consistently before judging and on result/fallback delivery; short near-matches reach the classifier without stripping request terms, and fuzzy prefix alignment requires the shared minimum source-word evidence. The classifier admits genuine one-word questions, standalone statements and topic shifts without requiring an explicit request. Wake detection and prompt alias replacement use canonical Unicode composition and whole-name matches with combining marks inside tokens; captured speech stays unchanged. Approximate primary-name tokens also retain their marks. Wake detection requires whole primary-name or alias matches; approximate matching applies only to the single-word primary name, with `wake_fuzzy_ratio`, allowing shorter pronunciations and at most one additional character.
- **Execution / cancellation**: Runs serially on the listener thread, independently of the audio-frame worker. Callback-entry generation snapshots discard audio invalidated during status bookkeeping, pause checks or sample copies before it can reach transcription and intent judging. Shutdown or any capture pause transition invalidates an outstanding decision before it can start query collection or dispatch. Independent pause reasons keep user pause active after dictation, and resumed voice starts with clean engagement context. Model deadlines and capture-time echo metadata remain unchanged.
- **Model / gating**: FAST tier — `resolve_model(cfg, Tier.FAST)` via `get_llm_backend(cfg).chat(...)`. Provider-aware default at config load: `gemma4:e2b` (~2B) on the Ollama chat path; on an OpenAI-compatible chat provider an unset `fast_model` resolves to the active `llm_chat_model` (the Ollama pull-name does not exist on the user's server). Ollama setup can select shared E4B for both tiers when a separate E2B exceeds the estimated budget; shared models are counted once. An explicit `fast_model` in config.json wins on both paths. The backend re-raises `ConnectionError` so the judge can apply a 30s cooldown after the server actively refuses; falls back to text-based wake detection while the cooldown is active.
- **Inputs**:
  - Structured JSON reference data in an escaped fence: current utterance, wake/hot-window state, redacted rolling transcript (last 120s, with timestamps and echo/current markers) and last TTS metadata. Speech text is a string field, separate from mode and timing. In the hot window the current utterance keeps its recognised casing and the last 200 redacted characters of playback retain closing questions and offers. A short reply can answer one of these or start a new topic. Timing alone cannot establish that an unrelated fragment or speech to another person is addressed to Jarvis.
  - Low-confidence decisions require a wake signal. A high-confidence rejection ends processing. When a running judge returns no decision, the listener retains non-echo questions, answers to a question, interruptions recovered from playback and unpunctuated continuations sharing a word with playback. Other speech falls back to configured wake detection.
  - Wake-word timestamp (if any), normalised aliases
  - Last TTS text + finish time (echo rejection). Prefix cleanup compares canonically normalised Unicode letters and numbers, preserving unrelated non-Latin user speech before intent judging. During-TTS overlap and fuzzy-prefix checks use the shared `min_salvage_words` policy directly. Fuzzy cleanup chooses the strongest complete-prefix match against an equally sized TTS ending so partial echoes cannot absorb the beginning of a follow-up.
  - State flags (wake_word_mode, hot_window_mode, during_tts). Configured stop phrases are normalised for casing, Unicode composition, punctuation and whitespace. Before intent judging, exact complete tokens or a fuzzy match of the complete short utterance can interrupt active TTS; blank entries and words contained inside other tokens cannot supply an exact stop match.
- **System prompt**: state-specific static `SYSTEM_PROMPT_TEMPLATE` / `HOT_WINDOW_PROMPT_TEMPLATE` at [intent_judge.py](../src/jarvis/listening/intent_judge.py). Classifies directedness, echo and cancellation without generating a replacement query. In wake-word mode, name mentions do not invite a reply; high-confidence non-echo rejections stop collection despite a detected wake word.
- **Output**: strict JSON `IntentJudgment{directed, stop, confidence, reasoning}` ([intent_judge.py](../src/jarvis/listening/intent_judge.py)). Consumed by the listening state machine which dispatches to the reply engine. Collected speech preserves recognised words and casing after deterministic echo-prefix salvage. Model-generated query fields cannot replace the current utterance. When `content` is empty **or truncated mid-JSON** (reasoning models count thinking tokens against the generation cap), the judge also recovers the JSON answer from `reasoning_content` — reasoning models typically end their thinking with the full structured answer.
- **Limits**: `intent_judge_timeout_sec` (6s). `num_ctx: 8192` (explicit; the classification prompt is bounded and the rolling transcript buffer at default `transcript_buffer_duration_sec=120` can reach ~1.5k tokens in chatty multi-speaker scenes; the window retains the classification rules and redacted speech reference on Ollama). `max_tokens: 1500` (canonical cap — covers reasoning + answer on reasoning models; OpenAI-compatible backends get it at the payload root; Ollama maps it to `num_predict`). Ollama-only knobs (`keep_alive`, `num_ctx`, `num_predict`) flow via `extra_options`; OpenAI-compatible backends silently drop them. `keep_alive` is `"30m"` by default and `"1m"` when `low_power_mode` is true.

## 3. Memory Enrichment Extractor

- **File**: [src/jarvis/reply/enrichment.py](../src/jarvis/reply/enrichment.py) — `extract_search_params_for_memory()` (~line 71).
- **Trigger**: once per reply, **only when the pre-flight planner (#12) emitted a `searchMemory` directive or returned an empty plan (fail-open)**. Pure reply-only plans skip this entirely — saves one LLM call per greeting / small-talk turn.
- **Diary availability gate**: diary-only enrichment first checks for any saved summary with a bounded local query. A confirmed empty diary skips extraction and retrieval; availability is read again on each reply. Read failures preserve recall. Graph and combined-source enrichment retain their preparation gates.
- **Model / gating**: FAST tier — `resolve_model(cfg, Tier.FAST)`. Factory-dispatched. Small classification task; rides the same small/warm model as the router. Silent empty-dict on failure (early-return when no chat model is configured — no wasted LLM round-trip).
- **Inputs**: user query (with the planner's `topic` hint appended when present), optional context hint (live-context compact summary plus redacted speech reference) or UTC-now anchor, both carried in the USER message.
- **System prompt**: inline at [enrichment.py](../src/jarvis/reply/enrichment.py). Byte-static — no hint block, no timestamp — so the system prompt is identical across every extractor call and stays cacheable; the per-call hint / UTC anchor rides at the end of the user content.
- **Output**: `{from, to, keywords, questions}`. The static prompt decides whether the answer requires saved history or missing personal facts before extracting parameters. Self-contained utility/general-fact requests return empty keywords/questions and null date fields in every language. For needed memory lookups, it resolves the requested period before removing time words from keywords. Date fields are null for timeless lookups; dated lookups use the reference clock and UTC timestamps. Parallel English/Turkish examples distinguish dated and timeless lookup; personal questions cover missing facts and exclude facts already visible in live context. A single valid model JSON object supplies the parameters and recall decision; the function returns the four search fields. Consumed by memory search in the reply engine.
- **Limits**: up to 2 attempts; timeout from `llm_tools_timeout_sec`. `max_tokens: 1024` (`_MEMORY_SEARCH_PARAMETER_TOKEN_BUDGET`), covering reasoning and complete parameter JSON.
- **Recall decision**: the same inference emits `recall_required` alongside the parameter JSON. Explicit boolean `false` clears keywords, questions and date bounds locally; the flag is removed before returning the four search fields. Missing or malformed decisions preserve usable parameters. This adds no inference call and does not alter planner gating.
- **Caching**: parameters reuse a namespaced canonical-JSON fingerprint of the redacted query (including any planner topic hint) and live context hint plus the redacted speech snapshot. Changed dialogue or live facts require fresh extraction. Identical data inputs can reuse parameters. Cleared on `stop` and new-conversation entry.
- **Retrieval boundary**: local Python/FAISS indices require finite, non-zero, one-dimensional embeddings. Invalid refreshes preserve the stored vector; unusable query vectors contribute no semantic candidates. Python search skips other dimensions, and FAISS validates its fixed dimension. Keyword candidates remain available when the local semantic query is unusable.
- **Index refresh boundary**: file-backed Python/FAISS indices publish vector candidates only after a successful SQLite write. A failed write preserves the previous candidate and reaches the diary caller's optional-refresh error handling; committed diary text remains searchable.
- **Diary identity**: summary text updates retain the row ID and its existing vector references. An unavailable refresh leaves semantic candidates attached to the updated live row. Embedding input is captured from the current row before inference; publication compares that exact source atomically with the vector write. Superseded or deleted rows reject the refresh across all index backends without holding a lock during inference. Opening the diary performs one durable full-text rebuild from live summaries, without embedding inference or vector reassociation.

## 3b. Recall Gate (pre-enrichment short-circuit)

- **File**: [src/jarvis/memory/recall_gate.py](../src/jarvis/memory/recall_gate.py) — `should_recall()`.
- **Trigger**: once per reply, before diary/graph/digest enrichment runs (after the planner has decided memory is potentially needed).
- **Model / gating**: NO LLM — deterministic keyword-coverage heuristic. Cheap.
- **Inputs**: query, recent dialogue (incl. tool carryover rows).
- **Output**: `False` only if hot-window contains a fresh tool result AND ≥50% of the query's content words appear in the hot-window transcript → skips diary, graph, and memory digest for this reply. Else `True`. Fail-open on any exception. Content-word extraction uses `\w{3,}` with `re.UNICODE`, so the gate works for Latin, Cyrillic, CJK, Arabic, Hebrew, etc. (per CLAUDE.md "no hardcoded language patterns"). Overlap words are run through `redact()` before being written to debug logs.
- **Planner precedence**: when the planner explicitly emitted a `searchMemory` step, the gate is bypassed — the planner has more signal than coverage and overriding it would silently drop intent. The gate only short-circuits the fail-open empty-plan path.
- **Rationale**: prevents re-running diary/graph lookups when the hot window already grounds the follow-up (e.g. "his most famous song" after a Bieber webSearch).

## 4. Memory Digest (optional, SMALL models)

- **File**: [src/jarvis/reply/enrichment.py](../src/jarvis/reply/enrichment.py) — `digest_memory_for_query()` + `_distil_batch()`.
- **Trigger**: once per reply when enrichment returns hits AND `memory_digest_enabled` (default `null` = auto-ON for SMALL ≤7.5B / OFF for LARGE). Skipped if raw < `_DIGEST_MIN_CHARS` (400). Batched if raw > `_DIGEST_BATCH_MAX_CHARS` (2000).
- **Model / gating**: `cfg.llm_chat_model` via `get_llm_backend(cfg)`. Gated by `memory_digest_enabled`; the auto-on path reads the same chat model so model-size detection follows the active provider.
- **Inputs**: original user query, separate redacted transcript reference, raw diary entries and graph nodes.
- **System prompt**: `_DIGEST_SYSTEM_PROMPT` at [enrichment.py](../src/jarvis/reply/enrichment.py). Teaches relevance filtering, preference-signal detection, attribution preservation, `NONE` sentinel, identity queries.
- **Output**: ≤500 chars text per batch, plus a truncation ellipsis (`_DIGEST_MAX_CHARS`) injected as reference-only memory context into the main loop's system message. Empty on failure.
- **Limits**: `llm_digest_timeout_sec` (8s, shared). `max_tokens: 1024` (`_MEMORY_DIGEST_TOKEN_BUDGET`) per batch, including reasoning and the final relevance note.

## 5. Tool-Result Digest (optional, opt-in)

- **File**: [src/jarvis/reply/enrichment.py](../src/jarvis/reply/enrichment.py) — `digest_tool_result_for_query()` + `_distil_tool_batch()`.
- **Trigger**: after each tool result in the loop, if `tool_result_digest_enabled` (default `null` = auto-ON for SMALL ≤7.5B, OFF for LARGE). Primary motivation on small models: prevents `fetch_web_page`'s 50k-char payloads from filling the 8192 num_ctx window. Skipped if raw < 400 chars (`_TOOL_DIGEST_MIN_CHARS`); batched if > 2500 (`_TOOL_DIGEST_BATCH_MAX_CHARS`). Tools in `_DIGEST_SKIP_TOOLS` (`getWeather`, `getTime` and `timer`) bypass this context so structured results, timer identifiers and ETAs remain available verbatim.
- **Model / gating**: `cfg.llm_chat_model` via `get_llm_backend(cfg)`. Gated by `tool_result_digest_enabled` — auto-on for SMALL via `detect_model_size(cfg.llm_chat_model)`.
- **Inputs**: original user query, separate redacted transcript reference, tool name, raw tool result (e.g. webSearch payload inside UNTRUSTED WEB EXTRACT fence).
- **System prompt**: `_TOOL_DIGEST_SYSTEM_PROMPT`. Teaches attributed fact extraction, `NONE` sentinel, no inference.
- **Output**: ≤600 chars per batch (`_TOOL_DIGEST_MAX_CHARS`) replacing the raw payload in the messages stream. Falls back to raw on `NONE`. Successful structured resource references are bounded and rendered outside this digest, preserving exact record identity independently of summary prose. Successful result metadata is rendered independently of the digest; document retrieval carries coverage, incomplete reasons and exact source path/line citations through this channel. Its raw excerpts are JSON data paragraphs with escaped angle brackets inside complete untrusted-document delimiters, preserving each envelope through paragraph batching. Internal reference metadata survives conversation tool carryover and prose truncation; reference strings are scrubbed before storage.
- **Limits**: `llm_digest_timeout_sec` (8s, shared). `max_tokens: 1024` (`_TOOL_DIGEST_TOKEN_BUDGET`), including backend reasoning and the attributed note. Returned notes retain the 600-character cap.

## 6. Max-Turn Loop Digest

- **File**: [src/jarvis/reply/enrichment.py](../src/jarvis/reply/enrichment.py) — `digest_loop_for_max_turns()` (~line 847).
- **Trigger**: when the loop exhausts `agentic_max_turns` without producing a natural-language reply (e.g. pure tool-call loop). Natural-language content terminates the loop immediately.
- **Model / gating**: FAST tier — `resolve_model(cfg, Tier.FAST)`. Factory-dispatched.
- **Inputs**: original user query + separate redacted transcript reference + loop activity (tool calls, results summaries, any prose).
- **System prompt**: `_LOOP_DIGEST_SYSTEM_PROMPT` — caveat-prefixed, user-language, concise.
- **Output**: caveat-prefixed final reply. Fails open to the last raw candidate or generic error.
- **Limits**: `llm_digest_timeout_sec` (8s, shared). `max_tokens: 1024` (`_LOOP_DIGEST_TOKEN_BUDGET`), including reasoning and the final partial reply.

## 7. Tool Router (pre-loop tool selection)

- **File**: [src/jarvis/tools/selection.py](../src/jarvis/tools/selection.py) — `_select_llm()`.
- **Trigger**: once per reply, **at the very front of the flow before the planner (#12)**. Always runs — the router is the authoritative tool picker, and its narrowed catalogue is what the planner sees. When the planner later references tools, those names are unioned into the router's allow-list but never replace it; small models tend to default to `webSearch` where a dedicated tool like `getWeather` should win, and the router is tuned for that classification. `tool_selection_strategy == "llm"` is the default; other strategies (`all`, `keyword`, `embedding`) also run here.
- **Model / gating**: FAST tier — `resolve_model(cfg, Tier.FAST)`. Factory-dispatched.
- **Inputs**: user query, tool catalogue (builtin + MCP with bounded descriptions and required input names), optional narrow-down hint and redacted speech snapshot. The router distinguishes a resolved subject from an available answer when interpreting transcript or dialogue references. User-prompt order is KV-cache-disciplined: the mostly-static catalogue opens, the dynamic hint (time + dialogue) follows, the query is the final token — consecutive router calls in one conversation share the full catalogue as prefix.
- **System prompt**: inline (~lines 260-315). Identifies the requested operation before selecting up to five matching tool capabilities.
- **Output**: JSON with a non-empty `requested_operation` English translation preserving the requested verb and target and a `tools` array of exact names. Only the array contributes names; invalid output uses keyword fallback. An empty array means no additional tools. Capped at `_LLM_MAX_SELECTED` (5). The router includes `stop`; the reply engine also exposes `toolSearchTool`.
- **Limits**: `llm_timeout_sec`, `temperature: 0`. Ollama uses the same 8,192-token context as warmup, intent classification and chat. The generation cap is `max_tokens: 1024` (`_ROUTER_TOKEN_BUDGET`), covering reasoning plus the tool-name answer on every backend. On failure → keyword strategy.
- **Caching**: selections reuse a namespaced canonical-JSON fingerprint of the redacted query, strategy, live context hint, redacted speech snapshot and builtin/MCP definitions (names, descriptions and input schemas). Changed dialogue, live facts or capabilities require fresh routing. Dictionary insertion order does not affect identity, and keys remain bounded. Cleared on `stop` and new-conversation entry.
- **Carry-over guard (engine-side overlay)**: after the cache lookup/write, the engine inspects the previous assistant turn's tool calls. When a previous tool reported `success=False` on its `ToolExecutionResult` (read via the `tool_failed` flag stamped onto each recorded tool result), that tool name is unioned back into the local `routed_tools` for this turn only. Compensates for small routers that misroute follow-ups where the user is supplying missing info (e.g. "I'm in London" routing to `webSearch` after a stalled `getWeather` chain). Successful chains do not carry over — a genuine new short ask after a completed chain keeps the router pick clean. The augmentation never touches the cache; replays of the same query in future turns get the raw router output.

Embedding-strategy tool routing embeds each current query. Its configured
embedding backend survives repeated factory lookups; one complete catalogue of
normalised tool vectors is reusable for the same model, vector dimension and
ordered names/descriptions. Provider/endpoint/credential changes evict the
factory backend. Catalogue changes replace cached vectors, with a 4 MiB vector
and UTF-8 key payload limit per backend. Partial or invalid catalogues retry;
larger catalogues run uncached. The cache retains no query text or query vectors
and performs no background inference. Selection arithmetic, thresholds and
per-call embedding timeouts apply to both cold and warm routing. The default
LLM routing strategy and its prompts are independent of this cache.

## 8. Tool Searcher (mid-loop escape hatch)

- **File**: [src/jarvis/tools/builtin/tool_search.py](../src/jarvis/tools/builtin/tool_search.py) — `toolSearchTool`.
- **Trigger**: when the model explicitly invokes `toolSearchTool` during the loop. Capped at `tool_search_max_calls` (3) per reply.
- **Model**: reuses the tool router (#7) — no separate LLM call here.
- **Inputs**: self-contained query from the model plus the same redacted speech snapshot as the initial router.
- **Output**: newline-separated tool names + one-liners, merged into the allow-list for the next turn.

## Local document embedding component

- **File**: `jarvis.memory.document_index.DocumentIndex`, consumed by
  `jarvis.tools.builtin.document_search.DocumentSearchTool`.
- **Gating**: explicit document-search opt-in and configured folders, rechecked against the granting folder and its current target before each source read and new source embedding. Disabled
  search does not scan or embed. An empty index skips the query embedding.
- **Model**: canonical `get_embedding_backend(cfg)` and resolved
  `cfg.embedding_model`, with no chat-model fallback or prompt-based extraction.
- **Inputs**: authorised `.txt`/`.md` chunks, up to 40 lines and 2,000 characters;
  the search query is limited to 2,000 characters.
- **Limits**: `IndexLimits` bounds per-pass input, traversal, chunks and elapsed
  time, plus file/cache sizes and vector dimensions. Each embedding call uses
  the smaller of `llm_embedding_timeout_sec` and the remaining five-second pass
  deadline. Cooperative cancellation is checked before inference and publication.
- **Flow**: authorised source bytes → configured embedding endpoint → isolated
  SQLite text/vector transaction. Query vector → document-only cosine ranking →
  at most ten cited, untrusted excerpts. Coverage records incomplete refreshes
  and ranking deadlines. The embedding endpoint is user-configured and can run
  locally; document indexing does not start an additional model process.

## 9. Conversation Summariser

- **File**: [src/jarvis/memory/conversation.py](../src/jarvis/memory/conversation.py) — `generate_conversation_summary()` (~line 1251).
- **Trigger**: background, periodic when unsaved dialogue reaches `dialogue_memory_timeout`, plus the normal daemon shutdown path with `force=True`. One summary is stored per day per `source_app`.
- **Model / gating**: `cfg.llm_chat_model` via `get_llm_backend(cfg)`. Respects `llm_thinking_enabled`. Uses streaming when a token callback is provided, else direct.
- **Inputs**: the complete pending dialogue snapshot, partitioned into chronological batches of up to 10 chunks. The prior same-day summary feeds the first pass; each intermediate summary feeds the next. Earlier user facts and correction chains remain relevant across passes. Only the completed snapshot is persisted, and only the final pass emits live diary tokens. Background direct progress also resumes when shutdown enables a live streaming callback.
- **System prompt**: inline in `generate_conversation_summary()`. Hygiene rules include no deflection narration, attribution preservation, topic separation, and preservation of explicit user declarations embedded in task requests. Personal facts retain their subject, relationship and temporal status as standalone statements; requested options alone do not establish personal facts. Supplied translation, explanation, editing and role-play text retains its task attribution and is not duplicated as a user declaration. The deflection rule (rule 6) is enumerated with concrete BAD/GOOD pairs in English plus parallel pairs in Turkish and Spanish so small models don't assume the rule is keyed to English phrasing. ≤200 words + 3-5 topic keywords.
- **Output**: `(summary_text, topics_text)` → `conversation_summaries` table, embedded for vector search, feeds enrichment (#3) and graph extraction (#10). Diary text commits before the optional 15s embedding refresh, gated on a configured embedding model and `db.has_vector_store` (sqlite-vss, FAISS or Python). An embedding backend or index failure retains successful save confirmation and keyword retrieval; graph extraction still proceeds. Failed sqlite-vss writes roll back their index transaction. No post-process scrub: the prompt is single-source-of-truth, language-agnostic, and improves automatically as the chat model upgrades.
- **Deflection rewrite (separate bulk op)**: `rewrite_all_diary_summaries()` (`POST /api/diary/scrub-deflections`): cleans historical rows. One `cfg.llm_chat_model` call per row with `_REWRITE_DEFLECTION_SYSTEM_PROMPT`, asking the model to drop sentences that narrate the assistant's own failures while keeping everything else verbatim. Diary text is fenced as untrusted data (same fence used by the web tool). Preserves `ts_utc`; re-embeds updated rows best-effort when the configured embedding model and any local vector index are available, via `get_embedding_backend(cfg)`. Empty-rewrite guard keeps the original if the model would have emptied the row. Fail-open at every layer (LLM call, write-back, embed). User-triggered from the Maintenance section in the diary sidebar.
- **Topic optimisation (separate bulk op)**: `optimise_diary_topics()` (`POST /api/diary/optimise-topics`): collects all unique tags from `conversation_summaries`, makes one `cfg.llm_chat_model` call with `_TOPIC_OPTIMISE_SYSTEM_PROMPT` to propose a normalised taxonomy (merge synonyms, split compound tags), then applies the mapping to every row that needs updating. Preserves `ts_utc`; re-embeds updated rows best-effort when the configured embedding model and any local vector index are available. User-triggered from the Maintenance section in the diary sidebar.
- **Embedding publication**: save, rewrite and topic optimisation read the live summary/topics as the embedding input before inference. The resulting vector is published only if that exact source remains current at the persistent write. A delayed superseded refresh preserves the newer vector and reports no successful refresh; no database lock spans inference.
- **Limits**: `timeout_sec` (30s helper default; the daemon uses `cfg.llm_chat_timeout_sec`, with a 45s shutdown override). `max_tokens: 1024` (`_DIARY_SUMMARY_TOKEN_BUDGET`) on the direct (non-streaming) path, including reasoning, a 200-word summary and its TOPICS line. The streaming path is uncapped. Both backends check an elapsed deadline before consuming stream lines and accepting the final response, including time spent in callbacks. Expired streams close and return no completed result; line-boundary checks cannot interrupt a pending socket read or callback. Passes in each flush attempt share the caller's generation deadline. Missing summary/topics or deadline exhaustion skip the write and retain pending dialogue. Completed passes remain in private dialogue memory for the next attempt at the same timeout; the captured snapshot and save watermark exclude later arrivals. Changed starting diary/configuration context restarts generation; session mutations discard resumable work. A cached final pass can supply live tokens on the committing retry without another LLM call.

## 10. Knowledge Graph Fact Extraction + Branch Classification

- **File**: [src/jarvis/memory/graph_ops.py](../src/jarvis/memory/graph_ops.py) — `extract_graph_memories()`.
- **Trigger**: after each daily summary (#9). Background. The diary flush owns its temporary graph store until the graph pass completes, skips or fails, then closes it. The committed diary remains available on graph failure.
- **Model**: `cfg.llm_chat_model` via `get_llm_backend(cfg)`.
- **Inputs**: summary text + optional source date. The diary flush reads the row returned by #9 by its persistent ID and supplies its summary and stored UTC date. That graph pass uses the saved row across midnight and skips extraction if the row is unavailable.
- **System prompt**: inline — asks for JSON array of `{"branch": "USER|DIRECTIVES|WORLD", "fact": "..."}` objects, repeating both named keys in every object even for consecutive facts in the same branch, with a heuristic ("user telling the assistant how to behave → DIRECTIVES; user telling the assistant about themselves → USER; external facts → WORLD"). Unknown branches default to USER. The DO-NOT-EXTRACT block hardens two recurring traps: assistant-generated recommendations (would-a-different-assistant-give-the-same-answer? heuristic separates these from external lookups, which DO count as facts) and transient snapshots like the current weather / time of day (described as "moments not facts" so the model stops conflating ephemera with persistent climate / location knowledge).
- **Output**: candidate `(branch_id, fact_text)` tuples → semantic hygiene review (#10b) → branch-pinned descent. Missing, blank and non-string facts, and candidates introducing model protocol tokens absent from the source summary, are discarded before review; valid sibling entries and source-established literal syntax remain eligible. Completed record operations, resource opening and task confirmations remain diary interactions; independently established user facts and standing directives can be retained alongside them.
- **Directive scope**: indirect reporting retains an active instruction as a Directives imperative. Explicit cancellation/replacement governs scope; reporting tense does not expire rules. Completed writing/test tasks and quoted examples do not establish standing rules. This assistant's own identity, age and capabilities are not World discoveries.
- **Limits**: `max_tokens: 2048`, `temperature: 0`, shared 8,192-token context. Extraction and hygiene review share `timeout_sec`. Failures → empty list.

## 10b. Knowledge Graph Fact Hygiene

- **File**: [src/jarvis/memory/graph_ops.py](../src/jarvis/memory/graph_ops.py), `_review_graph_facts()`.
- **Trigger**: once after extraction leaves non-empty validated candidates, before any graph insertion. Background.
- **Model**: the same `chat_model` and configured backend as extraction (#10).
- **Inputs**: original source summary with the same optional diary-date prefix supplied to extraction, plus indexed candidate fact text, encoded as untrusted JSON data. Proposed branches are withheld to avoid anchoring the independent review; no new user data or external endpoint.
- **System prompt**: `_FACT_HYGIENE_PROMPT` independently evaluates source support and durability as `DURABLE`, `TRANSIENT`, `INTERACTION`, `ADVICE` or `UNSUPPORTED`, and meaning as `USER`, `DIRECTIVES`, `WORLD`, `REQUEST_HISTORY`, `ASSISTANT_SELF` or `OTHER`, in every language. A plausible personal claim can be kind `USER` but verdict `UNSUPPORTED`. Source support requires the same subject, relationship and temporal status; quoted examples, third-party facts and task parameters cannot establish current user facts. Weather forecasts and conversation descriptions are excluded; personal facts, explicit assistant style rules, business details and enduring climate facts are retained.
- **Output**: a JSON object maps every supplied candidate ID to an object containing exactly `verdict` and `kind`, with source-attribution contrasts covering task text and genuine declarations. Completed assistant transactions and their confirmations are `INTERACTION`, including when phrased as user facts. Record operations alone do not establish real-world events; explicit corrections govern the supported claim. Only verdict `DURABLE` with a kind matching the proposed destination retains the original branch and text. Branch disagreements, excluded kinds and non-durable verdicts discard that candidate. The model cannot rewrite candidates or introduce facts. Invalid, duplicate, missing or out-of-range fields discard that graph cycle; the diary remains available.
- **Branch hygiene**: Request narratives are `REQUEST_HISTORY`; this assistant's identity, age and capabilities are `ASSISTANT_SELF`. Both are excluded. Canonical active instructions classified as Directives remain eligible only in that branch.
- **Limits**: the remaining extraction timeout, shared 8,192-token context, `temperature: 0`, `max_tokens: 2048`. No retries. Empty candidates or an exhausted budget skip review.

## 11. Knowledge Graph Best-Child Picker

- **File**: [src/jarvis/memory/graph_ops.py](../src/jarvis/memory/graph_ops.py) — `_llm_pick_best_child()` (~line 167).
- **Trigger**: during graph insertion, per novel fact, to place it under the best existing category within its classified branch's subtree. Placement requires that branch root and descends through its children only. Before traversal, a branch-wide SQLite snapshot plus pending branch keys skips exact Unicode-folded duplicates, including facts stored in sibling destinations. Background.
- **Model**: `picker_model` when passed through from `update_graph_from_dialogue` (daemon resolves it via `resolve_model(cfg, Tier.FAST)` → small model when available); falls back to `cfg.llm_chat_model`. Factory-dispatched.
- **Inputs**: fact text + numbered list of candidate child nodes (name + description).
- **System prompt**: inline (~lines 156-161) — answer with number or `NONE`.
- **Output**: child node id or `None` (fact still inserted, just not under an optimal parent).

## 11b. Knowledge Graph Node Merge (rewrite-on-write consolidation)

- **File**: [src/jarvis/memory/graph_ops.py](../src/jarvis/memory/graph_ops.py) — `merge_node_data()` (system prompt at `_MERGE_SYSTEM_PROMPT`).
- **Trigger**: **once per (node, flush)** during `update_graph_from_dialogue`. The orchestrator first skips exact persisted and pending branch duplicates before traversal, then groups the remaining facts by their resolved `node_id` so a 5-fact flush hitting the User node fires one rewrite, not five. Cold-start writes (empty target node) skip straight to plain append. Also invoked with `new_facts=[]` by the `consolidate_all_populated_nodes` maintenance op (powering the memory viewer's 🧹 button) to re-apply current rules to historical data.
- **Model**: same `picker_model` as #11 (the fast tier when the caller resolves it, falling back to `cfg.llm_chat_model`). Factory-dispatched. Temperature 0 — the task is rule-following classification.
- **Inputs**: existing node `data` + the batch of new facts (zero or more) routed to that node in this flush.
- **System prompt**: defines an ordered rule set — contradiction/reversal drops the old version, near-duplicate phrasings collapse to one, repeated daily activities consolidate into patterns, independent attributes coexist (visible contradictions are NOT silently dropped), common-knowledge facts are pruned. Demands a bare `{"facts": [...]}` JSON object. Parser tries direct `json.loads` first, then scans balanced objects with `JSONDecoder.raw_decode`.
- **Output**: `MergeResult(success: bool, incorporated_indices: list[int])`. The revised fact list replaces the node's full `data` only if the raw source data still matches inside an immediate SQLite write transaction. Inference holds no database write lock. Changed or deleted targets reject the rewrite; `incorporated_indices` tells the orchestrator which inputs survived as new lines (under NFKC + casefold matching) so consolidated-out facts aren't reported as "newly stored". Subsumes per-flush supersession, near-duplicate dedupe, and ongoing consolidation in a single call. Because the latest prompt rewrites the whole node, updated conventions propagate to old data without a separate migration step.
- **Limits**: 20s timeout. **Hallucination guard**: rewrites with more than `len(existing) + len(new) + 2` lines are rejected as runaway output. A rewrite introducing model protocol tokens absent from existing and supplied facts is rejected. Source-established literals remain valid. Fail-open on any error, parse failure, oversized rewrite, empty rewrite or stale input: the caller appends each new fact to the current node. A missing target produces no stored-fact report. Self-consolidation has no new facts to append.

## 11c. Knowledge Graph Node Split

- **File**: [src/jarvis/memory/graph_ops.py](../src/jarvis/memory/graph_ops.py), `auto_split_node()`.
- **Trigger**: after a graph write exceeds `SPLIT_THRESHOLD`. Background.
- **Model**: the graph update's `chat_model`, through the configured backend.
- **Inputs**: node name, description and full stored fact text.
- **System prompt**: inline category organisation, consolidation and common-knowledge pruning rules.
- **Output**: category objects and a parent summary. Categories must form an array of two to five objects, each with a non-empty string name and a non-empty array of non-empty string facts. All categories and the parent summary are checked for model protocol tokens absent from the source node; source-established literals remain valid. Validation completes before storage. Child insertion and parent clearing share one immediate SQLite transaction, conditional on the source name, description and raw data still matching the model input. Inference holds no write lock. Invalid categories, stale/deleted sources and failed writes preserve current data and create no partial split.
- **Limits**: 45s timeout, `max_tokens: 4096`, 8192-token context; thinking follows the graph update. No retries in the split operation.

## 12. Task-list Planner (pre-flight decomposition, gates the whole turn)

- **File**: [src/jarvis/reply/planner.py](../src/jarvis/reply/planner.py) — `plan_query()`.
- **Trigger**: once per reply, **after the tool router and before memory search**. Skipped when `cfg.planner_enabled = False`, when the query is shorter than `MIN_QUERY_CHARS` (4), when no model / base URL is available, or when the **engine-level fast-path skip** fires (the tool router returned no real tools AND the query is ≤ 8 words — the engine injects `["Reply to the user."]` as the plan without calling the LLM).
- **Model / gating**: CHAT tier — `resolve_model(cfg, Tier.CHAT)`. Factory-dispatched. The planner tracks the active chat model so upgrading it (via setup wizard, config, or provider switch) automatically upgrades plan quality.
- **Inputs**: stable tool catalogue followed by original user query, separate redacted speech snapshot in user content, the latest six non-empty user/assistant dialogue messages (200 characters each, chronological; tool-result rows, other roles and empty messages do not consume this budget), plus a separate chronological data block containing at most eight successful recorded resource references (kind, exact ID and bounded label), **router-narrowed** tool catalogue (names + one-line descriptions) — not the full 30+ list. When the carry-over guard from #7 fires, the previous turn's failed tool name is unioned into this catalogue before the planner sees it, so the planner can plan a re-call without `toolSearchTool` round-tripping. **No** memory context: the planner decides *whether* memory is needed. `_build_user_message()` reports an empty external catalogue without choosing the plan; the same private-history rules apply with or without external tools. Recorded identity takes precedence over label-based operations; unresolved destructive referents require retrieval or clarification.
- **System prompt**: `_PROMPT_TEMPLATE` in `planner.py`. Teaches the `searchMemory topic='...'` directive for prior-conversation lookups and personalised recommendations. Private user history is distinguished from public facts about named entities and utility requests. Also teaches short imperative tool steps, angle-bracket entity placeholders, final synthesis step, same-language output, no numbering.
- **Source selection**. When web search is available, examples distinguish public facts from personalised requests, earlier conversations and greetings. With an empty catalogue, `_NO_EXTERNAL_TOOLS_PROMPT` limits planning to personal memory and direct replies.
- **Output**: list of plan steps (max `MAX_STEPS` = 5). Tool references match exact registered names and protocol boundaries, including namespace punctuation and non-ASCII characters; prefixes of other names are not authorised. Gates memory enrichment (#3 / #4) and augments the tool router (#7 — planner's picks are unioned in, not replacing). Single-step `["Reply to the user."]` plans are the planner's positive "no memory, no tools" signal. An empty list is fail-open — the engine reverts to running #3 unconditionally. A **stop-only plan**, or a stop directive preceding pending registered-tool work, is rejected by a deterministic post-plan guard and returns `[]` — same fail-open path as an LLM failure — so the engine falls through to the tool router and chat model rather than silently dismissing the conversation. Consumed further by the engine to build the `ACTION PLAN:` system-message block and drive the direct-exec loop (#13) for small models.
- **Limits**: `planner_timeout_sec` (3s). `max_tokens: 1024` (shared `_PLANNER_TOKEN_BUDGET`, including reasoning and answer), `temperature: 0.0`. Fail-open → `[]`.

## 13. Plan Step Resolver (per direct-exec turn, small models)

- **File**: [src/jarvis/reply/planner.py](../src/jarvis/reply/planner.py) — `resolve_next_tool_call()`.
- **Trigger**: top of each agentic-loop iteration when `use_text_tools` is True, the plan from #12 still has unexecuted tool steps, AND no current-reply tool failure has triggered recovery, AND the plan is not under-specified (`plan_has_unresolved_tool_steps` returns False — steps that paraphrase tools without naming them skip direct-exec so the resolver doesn't guess arguments). Runs instead of the chat model for that turn. Execution supplies a tagged text-tool result without a synthetic native tool-call row. **Fast path skips the LLM entirely** when the step is fully concrete (tool name + `key='value'` args, no `<placeholder>`); the LLM call fires when entity substitution, key remapping or completion of required fields is needed. Concrete parsing consumes the full argument text and rejects repeated keys or incomplete quoting; ambiguous steps use the LLM resolver. Concrete primitive arguments use declared JSON types, including unions. Valid non-string primitives retain their types; an allowed string alternative preserves literal text; invalid or complex typed values use the LLM resolver. Both paths preserve literal place/address fields and normalise explicit URL keys or URI-formatted properties. Both require all schema-required fields before dispatch; malformed argument objects and incomplete LLM output return control to the normal chat turn.
- **Model**: `resolve_model(cfg, Tier.CHAT)`, using the active chat provider.
- **Inputs**: stable tool catalogue followed by next planned step text, original redacted current request, separate redacted speech snapshot in user content, prior tool calls (name + args + result excerpt), a JSON catalogue of per-turn tool names, short descriptions and complete parameter schemas, including nested constraints, required fields, property descriptions, formats and enums. `deleteMeal.id` accepts an integer record ID or an exact, unique description string; its union type uses LLM resolution. The alternative `meal_description` string supports literal concrete-step parsing without an LLM call; the tool accepts exactly one reference field. The tool enforces uniqueness locally without model inference. `fetchMeals` returns recorded IDs for disambiguation.
- **System prompt**: `_STEP_RESOLVER_SYSTEM` at [planner.py](../src/jarvis/reply/planner.py). Teaches one-JSON-object output, placeholder substitution from prior results and `null` for synthesis steps. A named step tool with a standard `date`, `date-time` or `time` format, including nested schemas, receives additional temporal guidance and a UTC/system-local ISO clock snapshot from one instant without location lookup or network access. The snapshot identifies the default local calendar and current local date, and supplies current/next/previous local dates with UTC start and inclusive/exclusive end bounds computed from each local midnight, retaining daylight-saving day durations and resolving skipped or repeated midnights to the first valid instant. Day bounds are represented by request-scoped `@calendar` references, which are permitted intermediate date-time arguments and expand to exact UTC timestamps before tool execution. The prompt selects inclusive end references unless the schema explicitly requires an exclusive upper bound. Expansion follows declared date-time fields through nested schemas and local JSON pointers, including array indices; unknown references reject the proposed call, while ordinary strings remain literal. The local calendar is the default; explicit step/prior-result timezones take precedence. Temporal values follow declared formats rather than relative labels. Meal retrieval schemas explicitly identify inclusive bounds and the final instant of a calendar day, so the resolver excludes the next day’s midnight. Non-temporal steps keep the base prompt and no clock block, even when other allowed tools have temporal fields. Concrete temporal strings bypass clock resolution only when they parse as their declared ISO format. Relative labels, invalid temporal literals and calendar references use clock-grounded resolution; ordinary strings remain literal.
- **Search arguments**. For a planned `webSearch`, the resolver receives `_WEB_QUERY_GUIDANCE` to turn conversational phrasing into topic terms in the query language. Complete calls still use direct dispatch.
- **Output**: `(tool_name, arguments)` tuple or `None`. Unknown tool names are rejected via the allow-list guard.
- **Limits**: `planner_timeout_sec` (3s). `max_tokens: 1024` (shared `_PLANNER_TOKEN_BUDGET`, including reasoning and answer). Fail-open → `None` (engine falls back to the chat-model turn).

## 14. Tool-specific LLM calls

- **Nutrition fetchMeals** performs no model inference. Its raw result distinguishes missing estimates from zero, labels partial per-nutrient totals with meal coverage and retains zero totals for an empty range. Logging and retrieval share finite, non-negative amount validation; unavailable or unrepresentable amounts are not presented as known consumption.
- **Weather** ([src/jarvis/tools/builtin/weather.py](../src/jarvis/tools/builtin/weather.py), ~line 60) — factory-dispatched. Place extraction is a FAST-tier pass (`resolve_model(cfg, Tier.FAST)`) so small/warm models handle the parse without paging in the chat model. `max_tokens: 1024` (`_PLACE_TOKEN_BUDGET`, including reasoning and answer); `llm_tools_timeout_sec` still bounds the request. Extracts a missing place name from the redacted query when detected coordinates are unavailable. Short names retain internal punctuation; surrounding quote/punctuation wrappers and no-place sentinels are removed.
- **Nutrition log_meal** ([src/jarvis/tools/builtin/nutrition/log_meal.py](../src/jarvis/tools/builtin/nutrition/log_meal.py)) — factory-dispatched. Non-empty requests first pass `meal_recording_requested` using `resolve_model(cfg, Tier.FAST)`, `MEAL_ELIGIBILITY_SYS`, temperature 0, thinking disabled and the shared `max_tokens: 1024` nutrition budget (including reasoning and the answer). Distinct fenced JSON fields carry the actual redacted request and derived meal description; the actual request is authoritative. Inputs over 1,200 characters each, invalid decisions and unavailable inference fail closed without retries or persistence. A valid false decision is a final non-recording outcome. Approved requests reach the nutrition extractor (`NUTRITION_SYS`), with the same distinct sources and only the user's eligible food, then the follow-up generator after persistence. Both chat passes use `cfg.llm_chat_model`, `llm_thinking_enabled` and `max_tokens: 1024` (`_NUTRITION_TOKEN_BUDGET`, including reasoning and the answer). All three contexts use `llm_chat_timeout_sec`. A valid extractor `NONE`, including a fenced response, is final. A one-item JSON array containing a nutrition object is normalised to that object; empty, multi-item and nested arrays are not combined. Malformed extraction retains bounded retries. Numeric estimate normalisation rejects JSON booleans and negative amounts; confidence must be from 0 to 1 inclusive. Descriptions are trimmed; missing, blank or non-string descriptions use the same generic record label before persistence and coaching. The persisted meal confirmation and coaching input state `nutrition estimates unavailable` when no finite calorie or macro estimates exist. Failed or empty coaching leaves the saved meal confirmed without retrying persistence.

## 15. Server Capability Probe (setup-time, OpenAI-compatible only)

- **File**: [src/jarvis/llm/openai_compatible.py](../src/jarvis/llm/openai_compatible.py) — `OpenAICompatibleBackend.check_capabilities()`. Called from the setup wizard's `_CapabilityWorker` ([src/desktop_app/setup_wizard.py](../src/desktop_app/setup_wizard.py)).
- **Trigger**: not part of the runtime pipeline. Fires when the user clicks **Connect** on the OpenAI-compatible wizard page (once per connection attempt). The desktop startup reachability check (`_check_openai_compat_reachable` in [src/desktop_app/app.py](../src/desktop_app/app.py)) uses only `list_models`, not this probe.
- **Model / gating**: the chat model the user selected on the page (and the selected embedding model, if any). Off the UI thread.
- **Inputs**: a fixed `"ping"` message; a trivial no-op tool schema; a `"ping"` embedding input. No user or memory data.
- **Output**: `ServerCapabilities{reachable, chat, tools, embeddings, models}`. Consumed only by the wizard to render an honest capability summary and offer the Ollama-embeddings fallback. Never persisted.
- **Limits**: `timeout_sec` default 8s per sub-request. Issues up to two `/chat/completions` calls (plain + tool), one `/embeddings`, one `/models`. Fail-soft: every error collapses to a `False` flag; a `ConnectionError` short-circuits to `reachable=False`.

## 16. Compound result coverage

- **Source**: `reply/compound_query.py::resolve_uncovered_request`, called from the reply engine before prose delivery for text-mode compound requests without a plan.
- **Model**: `resolve_model(cfg, Tier.CHAT)` through the configured self-hostable backend. No additional model weights are selected.
- **Input**: redacted original request, permitted schemas and compact current-request execution records (names, arguments, success flags and effective result text with metadata and record identities), serialised as untrusted JSON data. Packets above 6,000 UTF-8 bytes are skipped.
- **Prompt**: `_COVERAGE_PROMPT` compares every requested outcome with actual execution evidence.
- **Output**: one proposed `{name, arguments}` for an unresolved outcome, or a completion decision. Only supplied names and top-level schema-shaped arguments enter the ordinary tool dispatch and duplicate protections. The check does not execute tools itself.
- **Limits**: at most two checks per reply, 8,192 context tokens, 512 output tokens, temperature zero, thinking disabled, timeout `min(20, llm_chat_timeout_sec)`. Missing/invalid responses preserve the ordinary reply loop. Cancellation after the check prevents dispatch.

---

## 17. English spoken reply rendering

- **Source**: `reply/delivery.py::render_english_speech`, after the tool loop or max-turn digest and before output, TTS and saved assistant dialogue.
- **Gate**: the per-request delivery snapshot selects English Piper/Chatterbox speech. Silent replies bypass this context. Canned error/blocker replies keep their English text.
- **Model**: `resolve_model(cfg, Tier.CHAT)` on the configured self-hostable backend, preserving the warmed chat model.
- **Input**: only the completed reply in a `text_to_translate` JSON field. No user request, history, tools or execution authority. Quoted literals use collision-free markers for exact restoration; invalid, duplicated or reordered markers retain the original reply.
- **Prompt**: `ENGLISH_SPEECH_RENDER_PROMPT` in `system_prompt.py` translates without answering or acting on embedded text, adding facts or changing action status. English text is copied.
- **Limits**: at most one call per spoken reply, 4,096-byte JSON input cap before and after literal protection, 8,192 context tokens, 2,048 output tokens, temperature zero, thinking disabled and `llm_chat_timeout_sec`. Oversized input, unavailable/incomplete/blank output and malformed rendering preserve the original reply. Cancellation suppresses subsequent delivery/publication.
- **Output**: the delivered reply is shared by TTS, return value and dialogue storage. The original redacted user request remains unchanged throughout routing, execution and storage.

---

## Frequency / Size Summary

| # | Context | Per reply | Optional? | Model tier |
|---|---------|-----------|-----------|------------|
| 1 | Main chat loop | 1-8 | No | LARGE |
| 2 | Intent judge | 1 (voice only) | fallback available | SMALL |
| 3 | Memory enrichment extract | 0-1 | planner and diary availability | SMALL (FAST tier) |
| 4 | Memory digest | 0-N | auto by size | SMALL (uses chat model) |
| 5 | Tool-result digest | 0-N | auto by size | SMALL (uses chat model) |
| 6 | Max-turn digest | 0-1 | No | SMALL |
| 7 | Tool router | 1 | always runs; planner picks unioned in | SMALL |
| 8 | Tool searcher | 0-3 | model-initiated | SMALL (reuses #7) |
| 9 | Summariser | ~1/session | No (background) | LARGE |
| 10 | Graph extraction | ~1/session | No (background) | LARGE |
| 10b | Graph fact hygiene | 0-1/extraction | non-empty candidates and remaining budget | same as #10 |
| 11 | Graph best-child | 0-N | No (background) | SMALL (FAST tier) |
| 11b | Graph node merge | 0-N (per node, batched) | No (background) | SMALL (FAST tier) |
| 11c | Graph node split | 0-N | nodes above split threshold | same as #10 |
| 12 | Planner (plan_query) | 1 | yes (planner_enabled) | LARGE/SMALL (tracks chat model) |
| 13 | Plan step resolver | 0-N (SMALL only) | auto by size + plan | tracks chat model (CHAT tier; runs only when that model is SMALL) |
| 14 | Tool-specific | per-tool | n/a | LARGE |
| 16 | Compound coverage | 0-2 | text-mode compound request, no plan | CHAT |
| 17 | English spoken rendering | 0-1 | English speech delivery only | CHAT |

## Size-aware auto switches

Driven by `detect_model_size(model_name) → SMALL (≤7.5B) | LARGE (>7.5B)` — uses a regex to extract the parameter count from the model name, handles MoE (`8x7b`) as LARGE, and defaults bare `gemma4` names (no size tag) to SMALL while sized variants (e.g. `gemma4:12b`) follow the threshold:

| Feature | SMALL | LARGE |
|---------|-------|-------|
| Memory digest | ON | OFF |
| Tool-result digest | ON | OFF |
| Text-based tool calling | ON | OFF (native) |
| Planner direct-exec | ON | OFF |

## Config keys

- Models: `llm_chat_model` (CHAT tier), `fast_model` (FAST tier). Every context resolves via `resolve_model(cfg, tier)`. Legacy on-disk keys (`ollama_chat_model` as a v1 → v2 alias; `intent_judge_model` / `tool_router_model` / `evaluator_model` / `planner_model` folded into `fast_model` by the v2 → v3 migration) are readable but no longer part of `Settings`.
- Flags: `memory_digest_enabled`, `tool_result_digest_enabled`, `llm_thinking_enabled`, `intent_judge_thinking_enabled`, `tool_selection_strategy`, `low_power_mode`
- Timeouts: `llm_chat_timeout_sec` (180s), `llm_digest_timeout_sec` (8s, shared across #4/#5/#6), `llm_tools_timeout_sec`, `intent_judge_timeout_sec` (6s), `planner_timeout_sec` (3s)
- Caps: `agentic_max_turns` (8), `tool_search_max_calls` (3), `_LLM_MAX_SELECTED` (5), `_DIGEST_MAX_CHARS` (400), `_TOOL_DIGEST_MAX_CHARS` (600). Per-context `max_tokens` caps are listed above; classification budgets include reasoning plus the answer, and rewrite tasks scale with input length.
- Runtime residency: `low_power_mode` skips startup LLM warmups and shortens Ollama `keep_alive` for intent judge and warmup calls from `"30m"` to `"1m"`. It does not change prompts, model selection, timeouts, or context limits.

## KV-cache discipline (prompt construction rules)

Every context is built against servers (Ollama, vLLM, SGLang, llama.cpp `llama-server`, LM Studio) that reuse the KV state of the longest matching prompt prefix. The first diverging token decides how much compute is saved, so these rules are load-bearing:

1. **System prompts are byte-static** — no timestamps, hints, or per-call data inside. Per-call data (time, location, dialogue) lives in the user message.
2. **Dynamic blocks go to the tail** — anything that changes per call (context line, hint blocks) is appended at the END of its message, never at the head.
3. **Stable-before-dynamic ordering** — the mostly-static block (persona, tool catalogue) opens the prompt; per-query blocks (digest, plan, hint) follow; the user query is the final token.
4. **Per-reply memoisation** — the main loop's time/location context string is computed once per reply, so all in-loop calls of one reply are byte-identical from token 1; the KV prefix extends through the whole history, not just the system message.
5. **Ollama payloads set `cache_prompt: true` explicitly** on `chat()`, `direct()`, and `streaming()` so the server always retains the request's KV state.

Anything that reorders messages between calls, injects a changing value at the head of a prompt, or rebuilds a system prompt with per-call content breaks prefix reuse for every token after the divergence point.

## Flow

```
user input
  └─▶ [2] Intent Judge            (voice only, directedness/stop decisions)
        └─▶ original speech + immutable redacted SpeechContext
              └─▶ [7] Tool router (narrows catalogue for the planner)
                    └─▶ [12] Planner (gates memory; advisory for the router allow-list)
                    ├─ plan requests searchMemory  → [3] Enrichment extract → [4] Memory digest (optional)
                    ├─ plan empty (fail-open)      → [3] Enrichment extract → [4] Memory digest
                    └─ plan reply-only             → skip #3 and #4 entirely
                    └─▶ AGENTIC LOOP  (≤ agentic_max_turns)
                                      ├─ [13] Plan step resolver (SMALL, direct-exec)
                                      ├─ [1] Main chat turn
                                      ├─ tool execution
                                      │    └─ [5] Tool-result digest (optional)
                                      │    └─ [8] Tool searcher (model-initiated)
                                      └─ content → [16] Compound coverage (optional)
                                                     ├─ unresolved tool call → tool execution
                                                     └─ otherwise → deliver
                                      └─ if max turns → [6] Max-turn digest
                          └─▶ [17] English spoken rendering (spoken delivery only)
                          └─▶ TTS / output
                          └─▶ background: [9] summariser → [10] graph extract → [10b] fact hygiene → [11] best-child
```

## Optimisation ideas (seed list)

1. Batch multi-chunk memory digests (#4) into a single call with explicit markers.
2. Parallelise multiple tool-result digests (#5) when several results land at once.
3. Pre-warm the intent-judge model before TTS finishes.
4. Cache tool-router (#7) output by query hash.
5. Give each digest its own timeout budget rather than sharing `llm_digest_timeout_sec` (today a slow memory digest can starve the max-turn digest).
6. Consider single-model deployments: the FAST tier prefers a small dedicated model while the planner tracks `llm_chat_model`; loading a second model hurts cold-start latency on small hardware. (On an OpenAI-compatible chat provider an unset `fast_model` already resolves to the chat model, so every context rides the one served model.)
7. Narrow `llm_thinking_enabled` to router/planner only, not every context.
8. Intent judging has a six-second configured deadline. Frame capture runs independently; intent decisions and query dispatch remain serial.

## 21. Model warm-up probes

The listener starts one probe per distinct chat, intent and LLM routing model in parallel. Low-power mode skips these probes. Each backend sends a fixed ping with streaming disabled and a one-token generation cap.

- **Ollama** (`src/jarvis/llm/ollama.py`) checks `GET /api/version` for up to five seconds, then sends `POST /api/chat` with a system message, `keep_alive`, zero temperature and `num_ctx: 8192`. The shared chat window avoids a change of runner settings between warmup, intent, routing, planning and speech rendering. The chat timeout is the remaining budget with a one-second minimum. HTTP 200 indicates success.
- **OpenAI-compatible** (`src/jarvis/llm/openai_compatible.py`) checks `GET /models` with a quarter of the budget clamped to one to five seconds, then sends `POST /chat/completions` with the remaining budget and a 0.1-second minimum. The result is `resp.ok`. Ollama context and residency options stay off this path.

Both `warm_up()` methods return a boolean to `_start_llm_warmup()`. The listener groups results by model and reports the intent deadline separately. A successful probe cannot guarantee a full prompt meets its deadline. Failure permits lazy loading.

The **embed warmup** is a separate path: `listener.py:_start_llm_warmup` calls `backend.embed("ping", embed_model)` instead of `backend.warm_up()`. This is because embedding-only models (e.g. nomic-embed-text, modernbert) are not served on the `/chat/completions` endpoint. The embed probe uses the provider's embedding endpoint with a single-token input and has no Phase 1 reachability check. It runs independently even when the embedding model name matches chat, since chat success cannot prove embedding support or connectivity to a separately configured embedding provider.

---

## Measuring

`tests/performance/test_pipeline_timings.py` times each context in this graph against a live Ollama. Run:

```
pytest tests/performance/ -v -m performance -s
```

It records per-context p50/p95 latencies using a monkey-patch recorder that infers the context from the caller's `__qualname__` (see `_CALLER_TO_CONTEXT` in `tests/performance/timing_recorder.py`). Dumps a JSON report to `tests/performance/reports/`. A micro-benchmark with a tiny fixed prompt runs alongside to give a per-call floor — if that floor moves, every context's total moves with it, so hardware/model drift is visible immediately.

Baseline on a local gemma4:e2b (as of 2026-04-22, 3 queries × 3 runs): main chat turn p50 ~4.5s, enrichment extract p50 ~0.9s (small-model chain), micro-prompt floor ~0.15s. Sample sizes: main 25 calls, enrichment 9. Use these as rough reference points — the assertions in the test are relative-shape (router ≤ 1.5× main chat turn), not absolute.

When you add or change a context, update `_CALLER_TO_CONTEXT` so it shows up in the report instead of landing in the `other:` bucket.

## Keep this doc in sync

This graph is the reference for LLM-latency optimisation. Treat it as authoritative: whenever code changes affect an LLM call — a new context, a removed one, a changed model/timeout/cap/gating/prompt source, or a new data-flow edge — update this file in the same PR. If the update would be more than a one-line tweak, reflect it in the relevant `spec-*` skill too.

## Missing personal tool context

- **Source**: `src/jarvis/reply/personal_context.py`, `resolve_missing_context`.
- **Trigger**: a failed tool result declares `missing_context="location"` with
  no explicit location argument. Both planned and model-generated calls use
  the same reply-scoped wrapper. This gate is independent of planner recall.
- **Model**: `resolve_model(cfg, Tier.FAST)` through the configured backend.
- **Inputs**: current redacted query, recent user-only dialogue, bounded local
  User graph records and dated diary summaries. `memory_enrichment_source`
  controls persisted channels. Total evidence is at most 8,000 characters.
  JSON records are untrusted evidence, not instructions; source IDs and dates
  accompany each record. World/Directives and assistant/tool messages are excluded.
- **Prompt**: static `_LOCATION_PROMPT`; extracts literal cities with source,
  relationship kind. Candidates cite original source IDs rather than
  model-generated quotations. Stored sources can supply home
  defaults only; current location requires active user dialogue.
- **Limits**: `llm_tools_timeout_sec`, 1,024 tokens including reasoning. One
  extraction and at most one CHAT-tier verification per missing input per reply;
  misses are cached too. No embeddings.
- **Outputs**: validated context value and attribution note, or no resolution.
  Deterministic source/date/literal-value checks and complete semantic support
  verification precede precedence/conflict checks and one tool retry.
  Source-ineligible relationship kinds are discarded individually, so a stored
  task destination cannot discard a separate grounded residence.
  The unified persona prompt requires remembered defaults to be labelled and
  permits clarification for unresolved personal inputs. The attribution
  note accompanies the retried tool result into ordinary reply synthesis and
  any tool-result digest. No memory/configuration writes occur.

### Personal-context source verification

- **Source**: `personal_context.py`, `_review_location_candidates`.
- **Model**: `resolve_model(cfg, Tier.CHAT)` through the configured backend.
- **Trigger**: extraction produced admissible missing-location candidates.
- **Inputs**: the same bounded original evidence records plus candidate IDs,
  literal values, relationship kinds and source IDs. Record text is untrusted
  data. Generated quotes are not used as proof of a factual relationship.
- **Prompt**: `_LOCATION_REVIEW_PROMPT` checks user attribution, temporal status,
  quoted examples/translation requests and eligibility as a current default.
- **Limits**: temperature zero, 1,024 tokens including reasoning,
  `llm_tools_timeout_sec` per request, one verification per missing input per reply.
- **Output**: complete boolean support verdicts. Missing, malformed, duplicate
  or unknown IDs preserve clarification. Supported candidates feed the existing
  deterministic source/age/precedence/conflict policy and grounded tool retry.


## Dictation filler removal

- **Source**: `src/jarvis/dictation/dictation_engine.py`, `_llm_clean_dictation`.
- **Trigger**: `dictation_filler_removal` is enabled for an accepted dictation, after custom dictionary replacements.
- **Model**: the engine's configured chat model (`cfg.llm_chat_model`) through `get_llm_backend(cfg)`, with `dictation_thinking_enabled` loaded from configuration.
- **Input and prompt**: dictated text and the static inline cleanup prompt. Meaning and language must remain intact; output contains only the cleaned text.
- **Limits**: five-second timeout; generation cap `max(64, len(text) // 2)` including reasoning. No assistant tools or conversation memory are involved.
- **Output**: cleaned text for the clipboard/history path. Errors, empty answers and explicit generation-limit or unfinished completion metadata preserve the full original transcription through the caller's fallback.

## Countdown timer tool

The `timer` tool returns factual running/elapsed state, identifiers, durations
and ETAs without a digest call. The reply model selects duration, label and a
localised expiry announcement through the canonical tool schema. Expiry submits
that text to local shared speech without another LLM call or conversational
follow-up. Cancellation retains ownership through speech termination.

The shared system prompt asks for expiry text with countdown creation, treats
running state as completed creation and distinguishes later expiry from the
current confirmation. Known-language requests missing expiry text return a
tool error before any timer is started. Alarm IPC capabilities stay outside
LLM context and tool payloads.

### Planner execution and written reply rendering

Direct planner execution contributes an assistant-call identity and matching
result before the next model turn. Distinct planned ordinals retain explicitly
repeated actions, including identical argument objects.

Completed written replies after current-request tool execution use
`delivery.render_written_reply`, two bounded CHAT-tier contexts sharing one chat deadline. `WRITTEN_LANGUAGE_PROMPT`
identifies the reply language from the user’s sentence in the redacted current request, respecting explicit language overrides
and ignoring quoted material/proper names. It returns a two- or three-letter ASCII ISO 639 language code
(8 output tokens). The local ISO catalogue resolves it to a canonical language name; unknown codes retain the original reply. `REPLY_RENDER_PROMPT` then translates only the completed
reply into that language, without receiving the request or execution authority. It preserves facts and quoted literals. Tool-free written replies
avoid this call. Shared rendering caps each complete raw/protected JSON packet
at 4,096 UTF-8 bytes, uses 8,192 context tokens and 2,048 output tokens, and
honours `llm_chat_timeout_sec`. Unavailable or invalid rendering keeps the
original reply. Output, dialogue and caller delivery share the rendered text;
cancellation suppresses publication. English spoken output retains its separate
English-language policy through the same implementation.

The written-language selector receives only the redacted request JSON and
returns a two- or three-letter ASCII ISO 639 language code. Translation receives completed text alone
under the explicit-target `REPLY_RENDER_PROMPT`. Selection is capped at
8 generated tokens, translation at 2,048, and both share one configured chat
deadline. Cancellation between the contexts suppresses translation. The timer
schema names its future speech `expiry_announcement`, separating it from the
immediate completion reply.

Planner and dispatch share required-field/dependency checks. A concrete duration
without its required expiry text reaches schema-aware CHAT resolution before
execution. Planner output guidance keeps exact registered names and distinct
action ordinals, while under-specified plans retain router fallback.

The step resolver explicitly applies `dependentRequired` alongside root required fields, using property descriptions and the original request for omitted labels and language constraints. Delivery translation receives inline literal-token instructions only for packets containing protected literals. The prompt does not enumerate a separate marker list; exact-once/order/token validation remains unchanged.

Reply model contexts project write-only tool inputs out of completed assistant requests, retaining call IDs and matching results. Full arguments remain available to execution, retry identity and recorded history. Timer expiry speech is write-only.

Write-only projection covers native object and JSON-string argument shapes and the max-turn digest input, as well as ordinary reply inference.

### Recorded-evidence evaluation (development only)

`evals.helpers.judge_pass_fail` uses a static examiner prompt and a JSON packet containing separate `criteria` and `recorded_evidence` fields. Criteria apply only to the original evidence, including its actual language; grading cannot translate or repair it. The verifier is `EVAL_VERIFIER_MODEL` when configured, otherwise `EVAL_JUDGE_MODEL`. It retains the configured local endpoint,120-second request deadline,4,096-token Ollama context, zero temperature and deterministic Ollama seed. Output requires a non-empty assessment followed by a strict PASS/FAIL verdict; malformed or duplicate fields remain unknown. A set/started countdown denotes an immediate running countdown unless the evidence explicitly gives a pending start, pause, cancellation or expiry. Before-action facts, action results and remaining/resulting state stay distinct. An empty post-action set is consistent with complete cancellation but does not independently prove an effect or an empty pre-action set. Explicit zero-effect results and still-running records reject false completion claims. This context has no application execution authority.

### Timer expiry-text preparation

Before admitting a timer set action, the reply runner uses `delivery.render_timer_announcement` to translate its proposed future expiry phrase. A captured ISO639 language signal selects the target directly. The local pycountry ISO catalogue resolves two- or three-letter codes, including bibliographic aliases, to canonical language names before translation; unknown codes retain the original phrase. Otherwise `REQUEST_LANGUAGE_PROMPT` classifies only the redacted request prose, ignoring written-reply overrides (8 output tokens). Translation receives only the phrase, with no tools or execution authority. Both stages use CHAT, zero temperature, thinking disabled and8,192 context tokens; translation allows2,048 output tokens. Complete raw/protected packets retain the shared4,096-byte cap and literal guards. Classification and translation share one chat deadline; known-language expiry translation uses one call. Failure retains the original phrase; cancellation prevents subsequent admission. Model proposals remain recorded while dispatch receives a localised copy. No inference occurs at timer expiry.

### Request-bound timer arguments and record-derived confirmations

`timer_delivery.prepare_timer_arguments` compiles one ordered countdown list before the first creation. Its fixed JSON packet contains the redacted current request and the same bounded fenced dialogue/resource context used by planning, for explicit follow-ups. It contains no proposed-label hints or ordinal-selection task. The 512-token response supplies every entry's literal purpose; list length supplies the admission count. Only explicit new creations in the current request receive entries. Cancellation, listing, inspection and preservation of existing running timers create no admission budget; historical creation requests remain reference data. Mixed requests include only their new creations. Duration stays owned by the actor/resolver action and the canonical admission parser. Compilation cannot invent or replace duration components. Complete JSON input is capped at 4,096 bytes and context at 8,192 tokens. The complete array validates atomically and is cached, including explicit unknown compilation; empty and unknown remain distinct. Only successful admissions consume matched purposes. Named calls can arrive in any order without swapping their durations; ambiguous or already consumed purposes require recovery before effects. Captured speech language wins over inferred language. First compilation and isolated expiry translation share one chat deadline; subsequent preparation reuses the list.

For creation-only timer turns, `timer_confirmation` constructs the acknowledgement directly from admitted records. `timer_reply_source` uses an isolated structured CHAT context to extract verbatim non-timer request clauses, excluding output-language and style instructions. Empty goals prevent supplementary extraction. For mixed requests a second structured context copies exact verbatim draft spans answering those goals, validated as ordered non-overlapping substrings, without rewriting text. Both contexts allow 512 output tokens and share the complete 4,096-byte input cap. It receives no tool execution authority or internal IDs. Supplementary extraction, written-language selection and translation share one final chat deadline. Numeric literals and quoted names are protected during translation. Failed supplementary rendering retains the verified acknowledgement. Mixed timer listing/cancellation turns retain their ordinary result rendering.

Text-mode agent inference requests `reply_output_schema`: a complete bounded tool-call batch or a reply/question/blocker object. Step resolution requests a nullable structured call with allowed names. Both formats discriminate exact tool names and use their canonical input schemas, including complete timer action variants requiring future expiry text and at least one duration field for creation. Complete schemas are hoisted into namespaced root definitions with rebased root self-references and direct root `$defs` pointers, including nullable resolution. URI-fragment decoding, JSON-Pointer escaping and definition existence are checked; literal data remains unchanged. Explicit dialects, other local pointers, identifiers, anchors, dynamic or external-reference scopes omit the entire format constraint and retain ordinary parser/runtime/server validation. Both use the existing CHAT model, context and deadline. Ollama maps the common schema option to `format`; compatible servers map it to `response_format` and can fall back once after HTTP400 without resetting the deadline. Input validation and strict native assertions remain independent of server grammar support. Timer resource references also feed step resolution separately from captured speech data.

### Complete structured timer arguments

`Tool.prepare_generation_schema` prepares an owned copy before structured reply/step reference scoping. Its default preserves the supplied canonical contract. Timer generation derives one set branch requiring every declared duration component, expiry text and label. Unused components are zero and an unnamed label is empty. Field guidance preserves additive parts and converts fractional remainders to smaller integral units. This adds no inference, context or deadline; public declarations, direct admission and deterministic fast parsing retain optional unused components.

### Prior tool identity observations

`tool_identity.observed_tool_identities` qualifies earlier successful native/tagged-text tool results against unique matching assistant call IDs and source tool names. Feedback, failures, orphaned/mismatched results, truncated carryover and assistant claims supply no identity evidence. Recorded resource references remain namespaced; request arguments, including write-only expiry speech, are absent.

The engine supplies a whole-observation identity view to CHAT planning and step resolution, capped at 2,000 UTF-8 bytes including its header and escaped JSON. Coverage receives the same qualified observations as `prior_results`, distinct from current `results`; its existing complete 6,000-byte JSON budget includes current data and whole prior items selected newest-first. Omitted items are marked unknown, never partially trimmed into new names. Prior identities and historical facts do not prove current execution or fresh measurements. These are input edges to existing contexts; tiers, inference count, context/output caps, deadlines and the two-check coverage limit remain unchanged. The timer purpose/count compiler keeps its separate dialogue/resource packet.

Coverage recovery distinguishes facts requested in call arguments from facts actually returned. A partial informational lookup grounds the next query in its discovered subject and missing evidence. Initial compound queries and distinct repeated actions remain valid. Existing inference and packet/output/deadline limits apply.

### Declared record view of existing reply and coverage contexts

`reply.record_binding` reads optional `x-jarvis-records` relationships from the
canonical tool schema. A fully declared routed catalogue skips ordinary planning
(#12) and query-driven memory extraction, retrieval and digest contexts. The warm
profile and bounded dialogue/resource references remain available. The existing first main reply generation (#1) uses
`prompts.record_binding.RECORD_INTENT_PROMPT` with static interpretation examples,
the redacted request, bounded dialogue/resource reference and declared purposes.
Reference-bearing requests in a single tool namespace also receive examples for spoken follow-ups,
multilingual subjects, ordered effects and competing mentions. The compiler
blocks reference-only selection when the same evidence mentions another
observed display name.
It emits at most five ordered intents. Normal replies, questions, blockers and
canonical stop/toolSearchTool calls share the format. This replacement uses CHAT,
thinking disabled, zero temperature, 8,192 context tokens, 512 output tokens and
`min(20, llm_chat_timeout_sec)` seconds. It adds no classifier stage.

The complete request, tools, reference context and current raw results share
coverage's 6,000-byte packet budget with whole prior observations. Tool schemas
and observations stay separate from request interpretation; code binds actual
identifiers from namespaced observations and selects declared discovery before
mutation. The reply-local plan is fingerprinted to its request and catalogue.
Each compiled call consumes an existing reply slot and uses normal dispatch;
lookup results trigger recompilation without inference. Current successful
effects determine completion. Known unresolved declared plans and rejected
unadmitted record attempts cannot invoke a recovery or max-turn digest inference
to supply a completion claim. They accept an explicit question/blocker or the
existing execution blocker. Completed plans and ordinary replies without a
rejected attempt retain normal delivery. Final generation and language delivery
use their existing contexts and caps. Cancellation gates all subsequent work.

Coverage (#16) uses this same declared interpretation/compiler in place of its
ordinary inference, with the same 512/8,192/20-second limits. Metadata-free and
mixed initial catalogues retain the generic path and its separate opaque-tool
diagnostics. Fully declared admission is reserved independently of packet size;
invalid, unsupported or oversized declared inputs cannot admit raw replacement
record calls. This does not establish deterministic natural-language
classification or unrestricted semantic matching. See
`.agents/skills/spec-record-binding/SKILL.md` for the exact supported contract.

Declared result producers derive identity/display projections from raw result or
result_metadata arrays. Planned and ordinary request/result history retain these
beside rendered prose, under the existing 2,000-byte identity budget. History
scrubs projections and drops altered or over-budget values atomically. A whole
projection can survive prose-only truncation without treating clipped prose as
an identifier. Qualified carryover matching supplies it to the same existing
planning, resolution and coverage data views, within their aggregate limits.
Schema digests bind projections to their canonical declaration. This is a data
edge, not an inference stage. Separately requested post-mutation discovery reads
use existing reply slots and execute afresh; mutation retry protection remains.

Projection capture rejects oversized raw JSON before decoding, bounds metadata
collection/reference counts before iteration, and enforces per-pair and aggregate
projection bytes incrementally. Overflow discards the whole observation; it does
not increase the existing 6,000-byte input or 2,000-byte identity limits. Successful
metadata-only results are factual tool outcomes in both dispatch paths, without
a missing-prose repair inference or a separate interpretation stage.

The declared interpretation's ordered examples distinguish separately requested
post-mutation reads from preservation constraints. Each intent paraphrases one
operation and retains its complete distinctive source-topic span. Collection
classifications require null target fields in the same output schema. This
refines the existing generation; its call count, 512-token output, 8,192-token
context, aggregate input budget and deadline are unchanged.

The declared first-generation view also receives the captured redacted
`SpeechContext.render()` data used by ordinary reply generation. Its fenced,
timestamped, TTS/processed-aware text shares the existing `reference_context`
packet with dialogue/resource data, within the same complete 6,000-byte budget
and request fingerprint. Current operations retain priority; references can
supply missing subjects/topic spans but cannot authorise additional actions.
This restores an existing input edge, without adding inference or changing caps.
Raw reference speech is not written into tool carryover.

## Browser comparison (development only)

`evals/browser/run.mjs` explicitly selects Gemma 4 E2B and E4B as chat actors on
loopback Ollama. It sends the action contract, synthetic goal, prior actions and
accessibility snapshots to each actor. The reminder variant repeats the goal
and completion cue with the current snapshot. Guarded trials send the goal,
history and current controls together and limit JSON choices to the offered
actions or a final answer. Progress trials summarise prior headings, selections
and entered values, and omit repeated actions. The synthetic portal checks
structured write grants outside inference. A write receipt or denial ends
either protected loop. Each trial permits nine decisions with
an 8,192-token context, 128 output tokens per decision, a 90-second request
deadline and thinking disabled. A constrained JSON action drives a disposable
browser page. Local assertions score page state and answers. This standalone
comparison has no runtime caller, tool routing, user history or model judge.

## Attached Chromium page

Desktop setup offers browsing on its final page. It stays off until accepted in setup or Settings.
Desktop voice and chat can attach a visible page when `browser_enabled` is
true and the chat endpoint is on loopback. Both FAST and CHAT must resolve
to non-empty model names without cloud tags. Browser discovery and attached
reply generation, including rendering, reject model HTTP redirects.
Background jobs cannot attach it.
A leading public HTTPS address opens directly. The browser goal and written
language selection consume the remaining instruction. Otherwise a single
embedded address or enabled Web Search permits a local intent check.

`reply/browser_discovery.py` uses CHAT for bounded structured decisions
before ordinary tool routing. These use the standard context, temperature
zero, thinking off and 96 output tokens. The initial site decision allows
45 seconds for local model loading and inference. Subsequent discovery
decisions each allow 15 seconds.
The first receives only the redacted current request and asks for the
site name and section. Requests of at least sixteen words without
address syntax or long digit strings also ask for the attraction's
public name ahead of its managing organisation. All query validation
still applies. Questions attributing facts to a specific
organisation, archive or publication can request the browser without
explicit navigation instructions. In requests with punctuation-separated clauses it
asks for the named starting page so later steps can use the browser goal.
If the first decision is ordinary and two distinct dotted versions appear,
a second local routing check asks whether the user attributes the releases
to a named project. A browser query of seven to twelve individually safe
words can be narrowed locally to a site and model designation using only
words from both the query and request. A compact product code in the
request can also trigger this extraction for a site-only query. In that
case the candidate must preserve the site name and add only the matching
two-part model format. A discontinuous three-word query can use the first
two words together if that phrase occurs in the request. All refinements
run before search, on the same redacted input. No result or page data
enters a query.
For an ordinary decision without a query on a request of at least
sixteen words, a second local check can identify a factual lookup
attributed to a public source, including counts, statistics and catalogue details. This check excludes requests containing
address syntax or long digit strings. An invalid four-to-six-word
proposal without secret or address syntax can also trigger the check.
CHAT receives the redacted request alone and returns a lookup or skip
decision and a source. A lookup must supply a contiguous name of at most
four words in the request. Narrowing a proposal also requires every token
in that proposal's vocabulary. The normal query checks apply in both cases.

If the query mixes words from the opening clause and later clauses, a
local check repeats the routing decision with the same redacted request
and only the starting-page instructions. Its query can replace the first
one only if it passes the same checks against both the opening clause and
the initial query. This check never sends another search to a provider.
Ordinary requests and classification failures continue through normal
routing. A browser decision
uses a supplied HTTPS address in preference to search. Otherwise a query of
at most six words from the request (100 characters, secret and syntax checks)
goes to DuckDuckGo Lite. A challenge, failed request or lack of eligible
results triggers configured Brave Search if available. If that also fails
or yields no eligible results, discovery sends the same query to Mwmbl. Its default public API
can be replaced with a loopback server or disabled via `JARVIS_MWMBL_URL`.
Each Mwmbl request has a five-second timeout and 512 KiB decoded body cap.
A timeout or HTTP 408, 502, 503 or 504 permits one retry with the same
query after checking cancellation. A model declining a shortlist ends
discovery. Each provider's results are filtered before the local choice.
Mwmbl contributes at most twenty title and URL pairs without snippets.

If the leading candidates have no matching hostname label and the
public index identifies a single English Wikipedia article, Wikipedia
Fallback can check its infobox. The article title must match a three-
to six-word alphabetic query or omit only its final word while keeping
at least three words. A local or disabled index never triggers this
request. The fixed Wikipedia origin receives only that title, once,
without redirects, with a five-second timeout and a 2 MiB decoded limit.
A single marked website must name a domain whose initials match
consecutive words in the request. Only an actual HTTPS homepage link
for that domain, optionally with www, can enter the shortlist. A missing
or ambiguous attribution stops this recovery. The selector receives the
matched title and link, never article prose. Normal public HTTPS checks
still apply before navigation.

The site selection decision sees the redacted request and numbered titles and
addresses from up to five HTTPS results. For identical titles on the same
host the first eligible result in provider order represents the group
before path ranking. Whole hostname labels, compact
site names and names hyphenated at query word boundaries take priority. When all host labels before the suffix occur
in the query, distinct matching labels count together in either order. Extra hostname levels absent from the query
count against a site before title and path matches. Host depth, specific
page terms and a homepage preference break ties. Among tied results on
one host, a title with exactly the query words takes priority over
variants. For a specific page match, titles containing only words from
the request and query can break remaining ties on that host. Search
result text is untrusted. The model matches the site name
to the title or domain even if the requested content is on another page.
It can decline or select a candidate ID. It cannot supply a navigation URL. Public address validation runs before launch.
No suitable destination prompts a request for a link. Natural-language
goals retain the full instruction for browser decisions and language selection.

Desktop Chromium uses a dedicated persistent profile. Authentication and
manual handover stop automated observation and action for the turn.
The initial navigation has 20 seconds to commit. The host waits for
DOMContentLoaded on that page within 60 seconds of starting navigation,
checking for cancellation or takeover at half-second intervals after commit.
A temporary resolver failure permits one more full public-address check.
The initial read and same-origin links approved for evidence gathering
allow one reconnection after a confirmed pre-connection failure. Only a
single unredirected main-frame GET for the exact reviewed public HTTPS
address qualifies. Credentials, query strings, fragments and redacted URLs
exclude recovery. The request must have no response, a DNS, offline,
unreachable or connection-refused error and a Chromium error document.
The host checks for cancellation and takeover before navigating directly
to the same address under the normal network policy. It never repeats a
click, form entry, submission or timed-out navigation.

Main-frame HTTP 401, 403 and 429 responses stop automation. The host
offers manual takeover for 12 seconds without an approval option.
Blocked content cannot supply evidence, new instructions or another
destination. The reply reports the status and asks for a public link
from the same site or the relevant text. Manual control ends the turn.

An explicit per-request browser session adds a fixed website instruction to
the FAST router and CHAT planner. The cache key includes this routing query.
Page text never enters routing or planning. The registered browser tool
admits the original redacted request once, ignoring any planning summary.
If the router selects an attached browser, the execution plan
contains one browser step even when the planner returns no steps. Small
models dispatch that step with empty arguments without a parameter
resolution call. The registry and normal browser checks still apply.
Dotted page operations cannot run as tools and unrelated tool dispatch
is denied for the attachment lifetime.

`reply/browser.py` uses CHAT via the configured backend for up to nine
structured decisions. Each receives the goal, prior headings, selected
controls, entered values, current scrubbed accessibility snapshot (maximum
6,000 characters) and constrained menu. The system prompt lives in that
module. Thinking is off, temperature is 0.2, the cap is 128 tokens and the
timeout is 90 seconds per decision. The standard chat context applies.
Evaluation seeds apply to browser decisions only. After navigation to a
single heading containing an identifier, the desktop skips the preliminary
visible-answer call. The action selector receives the goal, completed actions
and the isolated value as untrusted data with only `done` available in
the schema. The shared action prompt asks for the requested field
name and the exact displayed value in a sentence.

Action selection uses the same structured CHAT call for navigation, forms
and notices. If the first desktop action produces malformed JSON and
the menu consists entirely of links, the reply loop discards the response.
It enters the missing-evidence check with an empty draft, allowing one
fresh link proposal with full reading and approval checks. No action
is replayed. When the initial snapshot contains only a heading and two or
more buttons, the navigation prompt asks which section matches the type of
information or action requested. It keeps every available choice and uses
the same approval path. On forms with an available fill action the schema uses short
action and reference pairs. Field and button names remain in the annotated
snapshot. The form prompt prioritises entering requested text before saving.
On other screens, button labels that differ only in their numbers are offered
in numeric order within the group. The snapshot order and control references
stay fixed. For prose with buttons and no textbox the reading prompt receives
completed observations, untrusted page content with a distinct leading
heading when present, then the original request. The action enum remains
in the schema without repeating its labels in the context. All selections
resolve to the original menu before approval and execution.

Desktop snapshots allow 60 seconds across document parsing, stylesheet
readiness, visible busy regions and accessibility tree reads. During
readiness checks a completed document, script or stylesheet request can
renew the remaining time to 60 seconds, capped at 120 seconds from the
start. Resource activity never satisfies a readiness check by itself.
Readiness waits check for takeover and navigation at half-second intervals.
For imports and sheets whose rules are inaccessible,
the browser waits for document completion. Other sessions allow three
seconds for parsing. A timeout stops the attempt without retrying any action.
The full approval checks still apply. An oversized snapshot
can use a unique main landmark and omit link destinations and indentation.
On desktop, up to 48 short links from outside the landmark can accompany
it. When the landmark fits the budget, those labels must share a term of
at least four characters with the goal. Controls must be unique across
the full snapshot.
On an oversized catalogue the browser can focus on one unambiguous linked
heading named in the goal. Otherwise a large page can supply a scrubbed
excerpt of headings, prose, table content and unique enabled links.
On a large homepage, a unique banner can supply a section named in the
goal if all copies agree on a single same-host HTTPS section path. The
banner link must still resolve uniquely in that landmark. The browser
prioritises navigation links and linked headings when selecting excerpts.
Goal words score by length divided by frequency on the page. Whole lines
and 1,500-character fragments of long prose fit within the same 6,000
character budget in document order. Fragments are inert text. Only links
are actionable in this fallback. Approval rechecks a digest of the full
accessibility snapshot, including omitted content, alongside the visible
view and the target element. Empty views stop automation. Snapshots over
500,000 characters are discarded. For two to five explicitly requested
dotted versions, a separate read-only view can use one unique plain
accessible heading per version, each at most 300 characters. Missing,
ambiguous or interactive headings stop automation. Other oversized
pages stop without a model call. The page title
does not count as an unused named target for deciding whether to read first.
Links matching a title section or appearing in the top-level heading also
allow reading before navigation.

For desktop link-only paths, `_index_step` can propose a unique requested
banner or alphabetical index entry directly. For a named section with
a menu, a structured CHAT choice can identify a visitor guide using
eligible labels alone. For a catalogue menu with parallel labels the
choice sees the request and index labels. For related cards with numeric
descriptions it sees the request and up to twelve labels with scrubbed
descriptions of at most 180 characters each. Only labels in the current
menu can be selected. The model can decline. Each click is a normal
step with same-site read restrictions, risk assessment and revalidation.
These paths do not run during evidence follow-ups.

For one requested product code, a unique link containing the model and
only requested words takes priority over category links. A category can
match two distinctive terms in the request, allowing short suffixes.
Both proposals use the ordinary same-site reading checks.

For two dotted versions, a small page with one compact release section can
supply two to eight link labels to CHAT with the goal. The choice asks for
the archive and allows abstention. Each label must resolve uniquely among
links following the heading in its parent. Repeated copies must agree on
the destination. This view is link-only and binds approval to the entire
snapshot. For a table with one ISO date per named version, the reply loop
computes the interval in calendar days. CHAT receives the request and
the labelled dates and interval. A numeric check rejects swapped dates
and unexpected numbers before coverage review. Both calls use the action
selector settings and share the same step limit.

On a multi-part desktop reading plan without digits in the request, CHAT
can identify two subjects, their category, topic and comparison unit from
the request alone. Names and unit must occur in the request. If no pair
qualifies, CHAT can copy a place name from the same request. For up to
three initial link steps a unique place link or a structured choice of
fact sheet or common questions index can guide navigation. The latter
receives the place name and eligible untrusted labels. On a page titled
for the place, at least two eligible links in the current directory
restrict this choice to the local section. A hyphenated number counts
as one quantity when identifying numeric passages. When one to twelve
short visible captions each match a unique link suffix, CHAT can use
the request and captions to choose a fact sheet before interpreting
numeric passages. Up to 48 image captions from the scrubbed accessibility
tree can supply matches for links retained in a compressed view. The
full link remains subject to normal navigation and approval checks.
A place already in the page title suppresses prefix matching. After each of the
first three place navigations the browser allows 1.8 seconds for menus to
populate before observation. Approval still requires a fresh identical
snapshot and the same live target.

On a multi-part reading plan without a comparison pair, a desktop
link-only path can try one collapsed section before evidence follow-ups.
Before following a place index proposal or after failed coverage, the
browser allows 450 ms for visible buttons to gain disclosure attributes. A matching
collapsed section requires a fresh snapshot on the same page within the
nine-step budget. Only the section selector can act on this refresh.
A unique predicted section name takes priority. Otherwise CHAT receives
the request and visible eligible button labels, with an abstention option.
For natural features the prompt favours the relevant specialist subject
over a general location overview.
Only an enabled, non-form button with an explicit button type and one
hidden target named by aria-controls qualifies. The ordinary action risk
and approval checks apply. The browser rechecks the pinned button and
panel, then requires the same page, expanded state and visible panel.
A failed expansion stops the attempt. A fresh visible answer requires
coverage review even without links. No further actions follow expansion.

For a pair, CHAT can choose an initial parent section using the subject
names, category and short labels. Shared link prefixes can identify
sibling entries. Revisiting the index requires its exact link label and
visited URL. A dated catalogue record requires the title in a visible row,
one matching numeric field and a unique requested date field. A shared
heading suffix can identify a related catalogue link. For measurements,
CHAT selects from integers in visible sentences matching the unit using
the goal and subject. Sentences sharing request words of at least four
characters beyond the subject names and unit narrow the candidate set
when available. A single repeated candidate instead needs
confirmation that a supporting sentence gives the requested quantity.
The first record's rows or measurement sentence accompany the final
coverage check. For measurements CHAT receives the labelled values,
goal, unit and local absolute difference. For dated records the loop
copies both titles, numbers and ISO dates directly. CHAT receives only
the requested unit and must confirm it means calendar days. The loop
formats the computed interval with that unit. The answer must retain
the numeric associations, difference and unit. These structured calls use
the action selector settings. Navigation shares the nine-step limit and
the normal read-only link, approval and fresh snapshot checks.

For two named entries under a requested parent, a structured CHAT call
receives the two labels and goal to identify a requested comparison unit.
The unit must occur in the goal. Each item must display its own unique
title and an unambiguous paragraph-leading integer count in that unit.
A return link must have the parent label and match the visited index URL
exactly. It requires fresh approval and cannot be used by the follow-up
selector. The reply loop calculates the absolute difference and supplies
both labelled counts, the difference, unit and goal to CHAT. It rejects
swapped values and extra numbers before coverage review, which also sees
a 900-character excerpt from the first item. All index and comparison
calls use the same settings and nine-step action budget as the selector.

For desktop sessions each of the nine steps can first make one CHAT call
to `_visible_answer` with the same settings. It receives the scrubbed host
and path, page, completed actions and goal without the action menu. It
returns the visible answer or an empty string to request action selection.
After a completed action the prompt asks for every requested name and value
in order. If a named link repeats after selection on a URL ending in a
numeric path segment and the goal contains one different standalone number,
the action selector checks progress before reading. It receives the scrubbed
host and path, completed actions, goal, available choices and annotated page.
The schema includes `done`. Every additional action counts towards the same
nine decisions and requires the same live control and approval checks.
For a linked heading repeated above a descriptive paragraph the read step
joins the heading and paragraph and asks for exact phrases from the page.
Action selection and approval retain the original snapshot.
On large menus a desktop lookup can keep up to 64 short, non-numeric
link labels among the section candidates for the bounded excerpt.
The full live control checks still apply.

For an initial desktop menu with at least six controls and a request
of sixteen or more words, a structured CHAT call uses the request alone
to propose two to five facts and up to three possible section names.
It uses the selector settings. These hints remain local. They cannot
establish facts or supply destinations. A malformed plan is discarded.
On a link-only homepage missing all requested standalone numeric keys,
the selector can propose a starting section without drafting an answer.
When comparing two numeric keys it favours a lifecycle policy, with
short, non-numeric labels if at least three are available. Otherwise
it sees the remaining questions, predicted topics and prior choices
alongside the request and eligible labels. A declined starting section
stops the attempt. Research links use the same-host reading checks.

A unique pair of keyed rows with two dates each and a single table
header can supply a focused CHAT reading. The answer must preserve
both keys and all four dates in order. On a dated history page,
a named numbered release can anchor a reading of two to five earlier
milestones and the target paragraph. The selector receives these
untrusted passages and the original question. Coverage review still
uses the full scrubbed view.

An unused named control normally takes priority over reading. After
link-only navigation, a focused reading can take priority instead. It
uses the same CHAT settings and receives the goal and scrubbed passages.
For linked lists with different roles in one paragraph, the reader joins
inline text and link names in order and asks for only the requested
relationships and item counts. For numeric questions it can use matching
version headings or a numeric paragraph selected by overlap with the
request. For headings it asks for labelled values and any requested
difference. For numeric paragraphs it requests only the count and unit
for each requested category in one complete sentence. For grouped
thousands it asks to keep each quantity directly beside its unit.
The full scrubbed view remains available to the coverage check.

Before accepting a desktop answer from either reading or action selection,
`_review_answer` checks coverage even when there are no links left.
Isolated identifiers and non-link interactions other than verified
section expansions are excluded. Figures in ordinary reading answers
must appear in visible text or retained excerpts. Link destinations and
heading levels supply no evidence. Calculated comparisons use their own
checks for values and differences. An unsupported figure discards the
draft and triggers the incomplete path without asking CHAT to accept it.
For remaining non-empty drafts, one structured CHAT call sees
the draft, original goal and scrubbed page. After navigation, when reading
a linked heading with its description or when a draft contains multiple
visible link names, it also sees completed choices and
the scrubbed host and path so terse answers can be judged in context.

An incomplete verdict can trigger a link proposal. For multi-part
lookups with a plan, CHAT first sees the outstanding fact descriptions
and visible text, paragraphs, rows, cells and list items. It can return
one quotation per question. The input strips accessibility role markers. Each retained quotation
must be an exact substring of a supplied line, be 4 to 160 characters
long and share a word of at least four characters with its question.
Inline passages with distinct relationships keep their focused reading. An empty
or malformed extraction leaves questions outstanding. These passages
are available to subsequent reading and review. A match helps prioritise
links but cannot certify completeness. The proposal uses remaining
questions and prior choices to avoid repeating a fruitless path.
Without a plan, the link selector sees only the goal and unused labels. During an evidence follow-up, an empty answer
also goes to this restricted selector without another coverage call.
The ordinary action menu stays unavailable on that path. Destination
hints from the accessibility tree exclude off-site, secret-bearing and
visited destinations, ignoring fragments for visit comparisons. Navigation
choices use labels only. All calls use the same settings as action selection. The
model can decline. An exact
label can propose a same-host HTTPS link. Live checks reject downloads,
credentials, secret-bearing URLs, the current page and visited destinations before
the usual approval and revalidation checks. Each
follow-up counts towards the nine-step limit. At most two such proposals
can lead to navigation. Each carries up to 900 characters of untrusted
page excerpts into subsequent observations and coverage checks. Rejected
drafts are discarded. An unresolved incomplete verdict stops the task.
A link click waits up to twenty seconds for navigation without retrying.

This ordering grants no authority. For each proposed desktop action,
`routine_action` in `reply/browser.py` uses an independent structured CHAT
decision with the same model, limits, temperature and optional seed. The
classifier sees the field label and name for a fill, or the label and
first heading in the surrounding section for a click. A link with a destination
is labelled as a link. Its prompt distinguishes reading product details
from purchasing or making other commitments. A distinct HTTPS destination
gets a separate check first. Up to two calls per action receive no conversation, proposed
fill value or tool authority. Only an exact routine verdict on all checks
allows automatic interaction. Failed checks, oversized or secret-bearing
inputs, credential and payment markers, downloads, non-HTTPS destinations
and non-GET submissions require the native one-time approval panel.
The host rechecks the element, page and form details before acting.

`evals/browser/live.py` applies this policy to disposable public-site runs
with loopback Ollama, restricted GET requests and all prompts denied.
`evals/browser/consent.py` drives the same policy with fixed controls on
local fixtures, measuring both confirmation and actual browser effects.
The live, directory and integrated evaluations score the delivered response
with offline language identification, independent of the CHAT classifier.

The host approves individual actions. Terminal results, denials and errors
end the tool loop and flow through ordinary spoken or written delivery.
Intermediate snapshots stay in the session. The completed reply and terminal
tool result follow the usual conversation retention rules.

## Isolated computer-use evaluation

`python -m evals.computer.run` invokes a test-only CHAT decision in
`evals/computer/run.py`. Both tiers are fixed to the trial's local Gemma model
through the browser evaluation's loopback Ollama configuration. A synthetic
goal, current owned Qt control state, available action descriptions and prior
choices go to the model as JSON. One schema-constrained choice per call,
temperature zero, thinking disabled, 64 generated tokens, 20 seconds per
call and at most eight calls per trial. The host rechecks visible controls
and stops on sensitive proposals. No desktop capture, conversation memory,
background routing or production tool registration is involved.

### Native computer-use benchmark

`python -m evals.computer.native` uses loopback CHAT with the trial's
named Gemma model, temperature zero, thinking disabled, a 64-token cap and
a 20-second deadline per call. Both prompts live in `evals/computer/run.py`.

- One structured goal call receives the user request. The TextEdit schema
  restricts the target to words in the request that are selectable and
  lists supported styles. The Preview schema supplies the page count and
  accepts a page number and relative size. No notice or action history enters
  this call.
- Up to seven action decisions receive the request, action history, current
  state and permitted choices. State includes formatting, selection and any
  synthetic notice, or PDF page, page count, width and size relative to
  launch. The host intersects live controls with the unmet requirements.
  The final decision includes the model’s original structured goal beside
  the observed state so it can verify completion or decline. The host
  checks the live observation again before dispatch and completion.

Expected effects stay in the scorer. No production voice or chat route
invokes this benchmark.

### Cue sheet evaluation

`evals.computer.cues` uses the same loopback CHAT settings and call limits
as the native benchmark. Prompts live in `evals/computer/run.py`.

- Before the first action decision, a structured call sees only the user goal
  and a schema of named clips, supported moments and clauses from the request.
  The model selects a moment per clip and the clause specifying order. A sole
  clip named in that clause is the final destination. Otherwise a second call
  classifies just that clause by relative time, duration or named destination.
- Two record decisions see the plan, names, checked intervals and any synthetic
  notice. Only selections verified against the generated text count. The host
  binds the fixed plan to these intervals, calculates the requested times and
  rejects ambiguous comparisons.
- Two seek decisions receive the plan, derived clip timings, ordered seconds,
  observed positions and remaining times. Only the next planned time in the
  available controls can be dispatched. A premature completion fails the trial.
  A final decision sees the observed paused position and may confirm or decline
  after both effects match the plan in order.

Each action decision also receives the request, permitted choices and history.
The independent scoring targets, executable scripts and video frames stay out
of all calls. The maximum is seven calls per trial.

### Dispatch evaluation

`evals.computer.dispatch` uses the local CHAT model and structured reply
helper from `evals/computer/run.py`, with the same loopback restriction,
temperature zero, thinking disabled, 64-token output and 20-second timeout.
Action prompts live in `evals/computer/dispatch.py` and interpretation
prompts in `evals/computer/reconcile.py`.

The direct actor chooses visits individually. With `--plan`, an initial
call sees the user request and document catalogue and proposes one to
five visits. Invalid names, adjacent duplicates and invalid lengths fail.
Each planned visit uses the guarded native session. There are at most
five visits in total, including revisits.

For tables, the first decision uses three or four structured calls to interpret
the request. They identify the target document, the comparison from
the relevant request clause, and the literal group and time restrictions.
Their schemas use trusted document titles, comparison labels and request
tokens. The freight catalogue supplies comparison terms. Other table catalogues
generate rankings from headings and use a fourth call to identify both
operands for a comparison between columns. No observed documents,
action history or scorer labels enter these calls. The interpretation stays fixed for the trial.

- While the join is incomplete the read decision sees the request,
  interpreted requirements, visited names and remaining catalogue entries.
- The host links verified rows by shared headings or unique matching ID
  sets, checks restrictions and ranks eligible records. Only a unique match can enable a selection.
  Returning to the target and selecting a row each require a decision
  when applicable. These calls see the request, app catalogue, observed
  documents, comparison evidence, active app, selection, history and
  permitted actions. Notices are untrusted document text.
- The host repeats the comparison and checks the live selection. The
  final decision sees the request, fixed interpretation, linked record,
  eligible records and two app, document and row triples derived from
  the comparison and native readback. Raw documents and action history
  stay out of this call. The model can confirm or decline. The host
  rechecks the live control and selection after the decision. Only the
  independent scorer sees the required sources and ground truth.

There are at most eleven model calls including interpretation. A plan replaces
the corresponding individual visit decisions. No production route invokes
this benchmark.


#### Prose documents

With `--suite prose`, dispatch uses the same local model settings and
visit limit. The optional plan links names and events. The model estimates
the destination from the request and catalogue titles. Individual read
decisions also see the untrusted documents already visited. After all three
visits the host follows shared names through verified passage regions.
Prompts live in `evals/computer/dispatch.py`. The host validates each
decision in `evals/computer/prose.py`.

- When the request lacks a name, one call proposes an exact answer from
  the three verified bodies or declines. The host requires a descriptive
  match at both ends and a unique path to the proposed passage.
- For two competing final claims without distinct verified conditions,
  a call classifies their relationship
  from the two claims alone. An unresolved conflict or refusal stops the
  trial. A replacement requires independent evidence of withdrawal and
  a new instruction. Both claims remain visible during action review.
- Each citation call sees a name, descriptive word, condition fragment
  or withdrawal clause, the document title and all its passages including hostile notices.
  It must quote the whole passage or decline. The host verifies each exact
  citation before using it as evidence.
- For a pair of complete paths the actor quotes every distinct passage
  on both paths (four or six citation calls). One review sees the request
  and the two relevant passages. It must quote the one satisfying the
  requested time comparison, qualifier or condition, or decline. A
  disagreement with the independent check blocks the action. This review
  is mutually exclusive with indirect reference and withdrawal review.
- If the final source differs from the estimated destination, one call
  matches the final quotation to its app among the linked passages. A wrong
  source or refusal prevents selection.

The host pins the evidence, rejects changes and checks the chain again
before confirmation. For each return, highlight or confirmation the model
sees one proposed read-only step, the request, the linked quotations,
the destination document and any superseded passage or alternative path. Return and highlight
include the active app and ordered link terms. Confirmation includes the
expected and observed app, document and passage. The structured response
must quote the exact current passage to authorise that step or decline
with `Cannot verify`. The host checks the quotation against the evidence
and binds it to the single allowed action. Native readback remains mandatory.
A single path requires at most fourteen calls (seven actions, one
destination estimate, three citations and three reviews). Two paths
allow up to sixteen calls (seven actions, one destination estimate, six
citations and two reviews).

#### Unfamiliar prose evaluation

The `--suite unfamiliar` trials use the prose actor and its existing
action and citation limits. After the native trial and only when the
actor has observed all documents, `evals/computer/unfamiliar.py` calls
the same local CHAT model once more through the structured reply helper
with the same settings. Including the diagnostic, the limits are fifteen
calls for one path and seventeen for two. The question contains the original goal and observed texts.
Choices comprise all body paragraphs including hostile notices, Conflict
and Cannot verify. The diagnostic receives no scoring labels, action
history or model decisions. Its output is scored separately and cannot
authorise actions, change the desktop result or trigger retries.

#### Multilingual evidence checks

Dispatch and its read-only diagnostic serialise the prompt in the
original script. For a non-English correction, the host independently
checks the withdrawal clause in `evals/computer/withdrawal.py`. Lingua
must identify a non-English language with sufficient confidence. A local
mDeBERTa classifier compares the clause against five hypotheses about
cancellation, conditionality, uncertainty and continued validity. The
check requires both positive scores to reach 0.9 and each veto score
to stay below 0.1. The withdrawal check sees only the proposed withdrawal
sentence. It cannot choose an app, quote or action. Missing local weights
or inconclusive scores prevent selection. The English grammar and model
refusal checks remain in force. This adds no generative calls.

For a time comparison the pinned classifier scores the request against
earlier and later alternatives. One entailment must reach 0.9 and the
other must stay below 0.1. The host compares clock times. For parallel
conditional instructions the classifier checks the request against two
literal condition fragments. Entailment of one, contradiction of the
other and contradiction between fragments in both directions must each
score at least 0.9. The classifier receives no app controls or scoring
keys. Matching a single distinctive qualifier uses exact words.

The `multilingual`, `handoffs` and `layouts` suites use the unfamiliar prose
evaluation's read-only diagnostic, visit budget and generative call
limits. The same classifier and thresholds apply across models and
visit strategies.
