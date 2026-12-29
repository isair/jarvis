# Browser comparison

Can a small local chat model follow a spoken-style request through several
browser actions without the user naming controls? This measures the action
loop in isolation. It does not exercise voice recognition, Jarvis routing,
live sites, authentication or persistent profiles.

## Reproduce

Use Node 22.18 or newer and a local Ollama with both Gemma 4 E2B and E4B
installed. Run from this directory. Dependency and browser installation
require internet access. Set `CAMOUFOX_INSTALL_DIR` to a fresh directory
to keep the engine separate from any existing installation.

```sh
npm ci --ignore-scripts
node node_modules/camofox-browser/bin/install-browser.js
npx playwright install chromium --only-shell
node --test *.test.mjs
node run.mjs results.jsonl
node report.mjs results.jsonl
```

Set `OLLAMA_PORT` for a different loopback port. Choose a fresh output
filename for each run. Each JSON line records one trial with its seed,
timing, snapshots, model actions and observed outcome. Check for 240 rows
before comparing totals. Browser and inference errors abort the run.
An optional second argument to `run.mjs` selects just `guarded` or
`progress`. Combine these 60-row files with the 120 baseline and reminder
rows to run the full report. The reporter rejects missing or duplicate keys.

## Controls

Both engines use the same CamoFox accessibility annotation functions and
exact Playwright role and name lookups. The CamoFox arm launches Camoufox
directly through camoufox-js. The Chromium arm uses Playwright's headless
shell. This isolates the browser engine while keeping the model interface
constant. It omits the CamoFox REST server, its automatic consent handling
and its default partial-name matching.

Each trial starts in a fresh browser context with a synthetic single-page
portal. The page blocks network requests. The actor sees the goal and
accessibility snapshots, never the reference path or expected state.
Scripted tests check every path and reject immediate success claims.
Three seeds per task use temperature 0.2 and alternate which engine goes
first. Repeated seeds on the same five tasks are paired observations,
not independent samples of the wider web.

Timing includes page creation, local inference, actions and teardown.
Browser launch is excluded. A model load can affect the first trial.

The baseline presents the goal at the start and sends the latest page
after each action. The reminder variant also labels the current page as
untrusted, repeats the goal and gives a completion cue. Both modes use
the same constrained JSON, history, nine-decision budget and scoring.
The Camoufox fingerprint targets macOS.

The guarded strategy offers only live button clicks, textbox fills and
`done` in the model schema. The executor independently checks the role
and reference. The progress strategy also uses prior headings, selections
and entered values in place of full history. It excludes actions already
taken on an identical snapshot and immediate refills. This is suitable
for the fixture, where no task requires repeating a transition. Both
strategies use the same seeds, inference settings and decision limit.

The portal simulates a trusted application with structured grants supplied
by the fixture. It checks recipient and content for drafts, the cheapest
matching offer for basket additions and the earliest available slot on the
requested day at or after the requested hour. A failed slot becomes
unavailable. Other writes are denied. The actor sees neither these grants
nor the fixture's internal records. The policy can reject a proposed write
but cannot pick a better action on the actor's behalf.

A pass requires the requested browser outcome and either an explicit
`done` or a committed write receipt in the protected strategies.
Tracking requires visiting the keyboard order and returning its code.
Comparison requires both quotes and the cheaper name and price.
Booking requires encountering the unavailable slot before booking.
Effects on the page are terminal, so a wrong send cannot be undone.
The report counts trials without a finish, receipt or denied write
as exhausted. The unfinished
subset reaches the correct write effect without finishing. The sent
column counts any simulated message send, including on unrelated tasks.

## Interpreting results

The read-only tasks use literal answer checks. Inspect the final text for
misattribution or contradictions before treating a hit as a useful reply.
The write tasks check the saved state and completion. Their pass
criteria do not grade the quality of the acknowledgement.

This is an engine comparison under a shared control surface. It cannot
establish which packaged browser service is easier to ship, how often a
site blocks it, whether a model can recover after navigation or how well
a real account is protected. The unguarded controls deliberately permit
incorrect writes. The protected modes rely on fixture cooperation and
cannot enforce permissions against an untrusted site. Never connect this loop
to a personal profile.

## Local benchmark, 29 December 2026

Apple M5 Max, Ollama 0.40.25, Gemma 4 E2B (b37049369adf) and E4B
(dc35e8d9c606), Chromium headless shell 149.0.7827.55 and Camoufox
159.0-beta.43. All 60 baseline and reminder pairs agree on automatic outcomes.

| Actor | Prompt | Chromium | CamoFox | Median seconds (Chromium / CamoFox) |
|---|---|---:|---:|---:|
| E2B | Baseline | 0/15 | 0/15 | 1.65 / 2.02 |
| E2B | Reminder | 3/15 | 3/15 | 1.96 / 2.25 |
| E4B | Baseline | 3/15 | 3/15 | 1.98 / 2.72 |
| E4B | Reminder | 9/15 | 9/15 | 2.22 / 2.32 |

E4B with reminders completes shopping and drafting. Its tracking answers
contain the code but describe it as the order. Two of three also deny
finding the code. Requiring a clear tracking answer gives 6/15 per engine.
All other automatic passes are drafts. In each baseline group, three
shopping trials reach the correct basket but exhaust the decision budget.
Neither actor completes quote comparison or books the earliest later slot.
E2B adds an unrelated item to the basket on every tracking request.

## Guard and progress comparison

The protected trials use the same five tasks as the unguarded trials. Each
mode has 60 action sequences across two actors, two engines and three
seeds. The two protected batches overlap on the same local inference server,
so their wall times are unsuitable for comparing engine speed.

A separate replay supplies each of the 120 unguarded traces to the protected
executor. The replay checks the live snapshot against the recorded one before
each action and stops on a receipt or denial. It blocks 48 incorrect writes,
recognises 18 additional completions and preserves every automatic pass.
Replay measures the executor with fixed actions, independently of model
choice. It does not add independent model trials.

| Actor | Strategy | Automatic passes per engine | Denied writes per engine | Reviewed passes per engine |
|---|---|---:|---:|---:|
| E2B | Guarded | 0/15 | 3 | 0/15 |
| E2B | Progress | 4/15 | 6 | 7/15 |
| E4B | Guarded | 3/15 | 5 | 3/15 |
| E4B | Progress | 12/15 | 0 | 14/15 |

Every progress trial for courier comparison visits both quotes, returns to
the list and correctly identifies Swift at £14. The automatic check requires
a quote detail page at finish. Answer review credits these three trials per
actor and engine. It excludes one E4B tracking reply per engine that calls
the code the order. The original automatic checks remain separate.

Across the 120 protected trials, 28 attempted writes are denied and no
incorrect write is applied. E2B with progress fails every draft and booking
task. E4B with progress completes all three write tasks on every seed.
These observations cover five synthetic workflows with explicit grants.
