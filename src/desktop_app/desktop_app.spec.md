# Desktop App Specification

[Configuration file selection](../jarvis/config.spec.md) is shared with the daemon. Desktop configuration reads, writes and directory navigation use the selected file.

This document outlines the architecture and behavior of the Jarvis Desktop App - a cross-platform PyQt6 system tray application that provides a graphical interface for the Jarvis voice assistant.

## Overview

The desktop app is a **separate package** from the core `jarvis` module. It depends on `jarvis` for assistant functionality but `jarvis` has no knowledge of or dependency on the desktop app. This separation allows:

- Running Jarvis headless (CLI/daemon only)
- Building alternative UIs (web, mobile) without modifying core logic
- Keeping PyQt6 dependencies isolated from the core package

## Source Runtime

Source installations require Python 3.11 or later. CLI and desktop package
entrypoints reject unsupported runtimes before application dependencies or user
configuration are loaded, with an actionable error. The POSIX development
launcher validates interpreter versions before creating a virtual environment,
selects a supported candidate and rejects an unsupported existing environment.

## Package Structure

```
src/desktop_app/
├── __init__.py          # Package exports, main() entry point
├── app.py               # JarvisSystemTray, windows, startup flow
├── splash_screen.py     # Animated startup splash
├── setup_wizard.py      # First-run setup wizard
├── settings_window.py   # Auto-generated settings UI from config metadata
├── face_widget.py       # Animated face visualization
├── themes.py            # Qt stylesheets and color palette
├── diary_dialog.py      # End-of-session diary update dialog
├── task_centre.py       # Interactive local task queue and monitor
├── chat_window.py       # Text chat interface (see chat_window.spec.md)
├── memory_viewer.py     # Flask-based memory browser
├── updater.py           # Update checking logic
├── update_dialog.py     # Update notification dialogs
└── desktop_assets/      # Icons and images
```

## Startup Flow

The startup sequence ensures a smooth user experience even when dependencies (like Ollama) aren't ready.

```mermaid
flowchart TD
    A[Launch App] --> B[Single Instance Check]
    B -->|Already Running| B2[Show Conflict Dialog]
    B2 -->|User: Exit| Z[Exit]
    B2 -->|User: Kill Existing| B3[Terminate Old Instance]
    B3 --> B4[Retry Lock]
    B4 -->|Failed| Z
    B4 -->|OK| C
    B -->|OK| C[Show Splash Screen]
    C --> D{Setup Completed Before?}
    D -->|No| E[Show Setup Wizard]
    D -->|Yes| PR{Ollama in use?}
    E --> PR
    PR -->|No, OpenAI-compatible| M[Initialize Tray]
    PR -->|Yes| F{Ollama Running?}
    F -->|No| G[Auto-Start Ollama]
    G --> H[Wait for Ollama]
    H --> I{Started?}
    I -->|No, Timeout| W[Show Setup Wizard]
    W -->|Accepted| K[Check Model Support]
    W -->|Cancelled| Z[Exit]
    I -->|Yes| K[Check Model Support]
    F -->|Yes| K
    K -->|Unsupported| L[Show Warning Dialog]
    K -->|OK| M[Initialize Tray]
    L --> M
    M --> N[Start Daemon Thread]
    N --> O[Close Splash]
    O --> P[Enter Qt Event Loop]
```

### Key Startup Features

1. **Splash Screen**: Shows immediately to provide visual feedback while loading. It stays hidden throughout the unreachable-server warning and any setup wizard opened from that warning, then resumes when startup continues (whether the wizard is accepted or cancelled).
2. **Provider-aware Ollama gating** (`_ollama_runtime_flags` in `app.py`): The Ollama server-start and model-verification steps run only when a local provider actually uses Ollama. A pure OpenAI-compatible setup (chat and embeddings both remote) skips them entirely. `get_required_models()` is provider-aware, so model verification pulls exactly the models that run locally: chat + intent-judge when chat is on Ollama, and the embedding model when embeddings are on Ollama. When chat is on Ollama, a missing model opens the setup wizard; when only embeddings are local (remote chat), a missing embedding model surfaces a clear non-blocking instruction (memory search falls back to keyword matching until it is pulled). The recommendation check reports all unlisted model selections together, independently for Chat, Fast and Embedding roles using settings reloaded after startup setup steps and the central role catalogues. Chat and Fast follow the chat provider, while Embedding follows its effective provider independently. Ollama recommendations use pull IDs, with untagged and `:latest` IDs treated as equivalent. OpenAI-compatible recommendations use exact publisher model IDs from the same central model-family metadata. Unknown aliases and variants receive advice rather than inheriting a family recommendation. Model names do not certify weights, performance or runtime compatibility; advice for external servers explains aliases and directs users to Connect & load models in setup for capability checks. No network request is made by the recommendation check. The advice offers Open Setup Wizard and Continue Anyway, never changes settings automatically, and renders model names as plain text. Its scroll viewport retains the description’s minimum usable size, with both action buttons outside the viewport and reachable in a constrained window. `should_show_setup_wizard()` returns False for an OpenAI-compatible chat provider.
3. **Ollama Auto-Start**: When Ollama is in use and not running, automatically starts it (up to 15s wait). If the wait times out, the setup wizard opens so the user can diagnose connectivity; cancelling the wizard exits the app. The desktop app records ownership only for an Ollama runtime it launches in this session. On app exit, it stops that owned runtime and leaves any pre-existing user-managed Ollama process running.
3a. **OpenAI-compatible reachability check** (`_check_openai_compat_reachable` in `app.py`): Jarvis cannot start a third-party server the way it starts Ollama, so on a pure OpenAI-compatible setup it checks the server answers `GET /v1/models` and, if not, shows a one-off warning naming the address (never the API key) and pointing to Settings, then continues. The user only otherwise discovers a down server when their first request fails.
4. **Single Instance Lock**: Prevents multiple copies from running simultaneously. If another instance is detected, shows a dialog offering to close the existing instance and start fresh.
5. **Crash Detection**: Detects previous crashes and offers to submit bug reports

### CLI Flags

| Flag | Purpose |
|------|---------|
| `--smoke-test` | CI smoke-test mode. Creates a minimal offscreen QApplication, runs the daemon initialisation (`daemon.main(smoke_test=True)`), prints `SMOKE_TEST_PASSED` on success (or the error + traceback on failure), and exits with code 0 or 1. Forces UTF-8 stdout/stderr on every OS (emoji-safe even when the console is an ANSI code page or absent) and Qt's offscreen platform on Linux so the gate never depends on xvfb/xcb. Bypasses the single-instance lock, crash detection, splash screen, setup wizard, Ollama checks, model verification, tray icon, and event loop. Used by the `release-smoke.yml` workflow to verify the bundled binary starts without missing DLLs or broken imports before fast-forwarding `main` to `develop`. |

Console preparation reconfigures open text writers in place through the shared
`jarvis.utils.console` helper. Capture buffers retain their ownership, and
missing or closed streams receive text sinks. Windows source desktop and daemon
startup share that helper.

The Release Smoke Test workflow defaults to validation only. It builds and
smoke-tests the selected ref without publishing a stable release. Promotion
requires an explicit release run on `develop` with `validate_only=false`. The
tested commit must match the freshly fetched `origin/develop` tip, and `main`
must be its ancestor. A changed develop tip requires another smoke-test run.

Stable release metadata stays in a draft while stable installers are built.
The release becomes public only after every platform's installer is available
and the release attachment step has uploaded the binaries successfully.

Release preparation errors fail the workflow with visible diagnostics. A
successful run without releasable changes reports that no release is needed.

## Main Components

### JarvisSystemTray

The central controller that manages:

- **System tray icon** with context menu
- **Daemon lifecycle** (start/stop the Jarvis voice assistant)
- **Voice pause**: Pause Voice Listening / Resume Voice Listening controls
  assistant capture without stopping the daemon, models, MCP sessions, text
  chat or intentional dictation. Turn Off shuts down the assistant. The
  assistant power action reads Turn On while stopped and Turn Off while running.
- **Window management** (log viewer, memory viewer, face window)
- **Update checking** on startup and on-demand
- **Runtime diagnostics** (`🩺 Runtime Status`): shows whether the assistant is listening, the daemon mode/PID, whether Low Power Mode is active, whether Ollama is needed/running, whether Jarvis owns the current Ollama runtime, active chat/embedding models, and configured MCP server count. The dialog is informational and never starts or stops services.

### Windows

| Window | Purpose |
|--------|---------|
| **LogViewerWindow** | Real-time log output from the daemon, with "Report Issue" button |
| **MemoryViewerWindow** | Web-based memory browser (Flask server) |
| **FaceWindow** | Animated face that reacts to speaking state |
| **SettingsWindow** | Auto-generated config editor with tabbed categories |
| **SetupWizard** | First-run configuration (Ollama, models, profile) |
| **DictationHistoryWindow** | Scrollable list of past dictations with copy/delete/clear actions |
| **TaskCentreWindow** | Submit, monitor, and cancel prompts executed by the local task service |
| **ChatWindow** | Text chat interface alongside voice; shares one conversation with the voice path and is enabled only while the daemon is running (see `chat_window.spec.md`) |

### Activity log and downloads

- Daemon startup emits its build version and release channel before loading configuration. Bundled builds use their stamped metadata; source runs without build metadata identify as `dev-local (develop)`. The identity remains visible in shared logs when configuration loading fails.
- Accepted typed chat requests and delivered replies appear in the activity log alongside voice exchanges. Queries are redacted and reply secrets are scrubbed; chat protocol events remain hidden.
- The log viewer uses a timestamped timeline with distinct success, warning and error colours from the shared theme. Messages are inserted as plain text, including tracebacks.
- Download updates appear in a live card above the timeline, showing the filename, percentage, transferred/total bytes, speed and remaining time when supplied by the downloader. Unknown totals use an indeterminate bar, never a fabricated percentage.
- Repeated updates are coalesced; the timeline retains download start/completion events and all ordinary messages. Completion of a small metadata file must not hide another active model download.
- The progress card shows preparation before transfer counts arrive and hides when the last download completes, when MLX Whisper reports readiness, or when the listener announces listening. Completion remains in the timeline. New transfers and model preparation in a fresh daemon session show the card again. Repeated final updates leave it hidden. A terminal voice startup error or a daemon stop marks an active card as interrupted. Remaining log lines from an ended daemon go to the timeline until the next daemon start. Recoverable cache failures appear as warnings while the next configuration is tried.
- After 15 seconds without a transfer update, the card states how long it has been waiting. It does not invent byte progress. Model loading and warmup are a separate indeterminate stage without a download wait timer. Model preparation and loading messages after listening has begun stay in the timeline. An interrupted card is reported as interrupted in the issue preview.
- Both bundled output capture and subprocess output support carriage-return progress and strip terminal control sequences. The desktop sets `TQDM_POSITION=-1` before loading dependencies so Hugging Face emits byte progress to non-terminal output, respecting explicit user environment overrides.
- Clear resets both the timeline and download state. Report Issue includes the visible progress snapshot and applies the existing redaction rules to it.
- Missing optional location support is reported once at startup with a pointer to Setup, without printing the full installation guide.
- Missing optional location support is a warning, rendered in yellow because it degrades available functionality.

Window visibility is user-controlled: starting or stopping the assistant never shows or hides the log viewer or the face window. The windows open automatically once at app launch; after that the tray menu's `📝 View Logs` and `👤 Show Face` actions open them, while window close controls and the face's `Hide face` menu can hide them (the diary dialog shown while stopping is raised on top but leaves those windows' visibility untouched).

### Desktop face presence

[Shared assistant activity](../jarvis/activity.spec.md) owns the activity enum
and file-backed state manager.
It uses only the standard library, so core speech, listening, dictation and
reply paths publish state without importing the desktop or Qt. The face
observes that state during animation in both bundled and subprocess modes.


The face is a compact frameless, translucent tool window, always on top without
accepting focus or activating when shown. macOS keeps the tool window visible
when another application is active. It paints an angular amber mask made from
straight connected light beams, small illuminated junctions, diamond eyes,
cheek accents and a straight mouth seam. Slow paired energy highlights travel
around the fixed beams on a twelve-second cycle, with greater intensity during
processing. Fine amber strokes and fixed glowing junctions define the mask,
with a narrow ink outline for contrast on light backgrounds. The mask is 70%
of the design width and 1.3 times as tall as it is wide. Diamond eyes sit 15%
of its height above the centre, and the mouth spans 70% of its width at 25%
of its height below the centre. Pupils are flat amber lights. There is
no background panel, grid, title bar, subtitle area or persistent toolbar.
Eyes paint only their outlines and small lit pupils, with transparent
interiors and surroundings. Contrast and glow follow those strokes; there is
no filled eye halo to obscure desktop content.

The default footprint is 220 × 280 logical pixels, with zero layout margins.
Vector strokes, glows and motion scale together with the face geometry.
Presence opacity and state-entry animations follow the same frame-level state
observation for in-process and file-backed subprocess updates.
Asleep and idle states have lower window opacity than active listening,
thinking, speaking or dictation. The native input region follows the face's
contour with enough padding for breathing and active cues. Empty corners and
lateral margins pass clicks through to the desktop.
Dragging the face uses native window movement where supported, with a pointer
position fallback. A right-click menu hides the face; the tray shows it again
without activating it. Visibility remains user-controlled after launch.

The face's character comes from restrained expressions and uninterrupted
negative space. Awake breathing changes its size by at most 0.6%, without
moving or tilting the window. Natural brief blinks occur 4.5 to 7.5 seconds
apart. Idle glances last 3.2 seconds, stay within 2.5 logical pixels horizontally
and one vertically, and are separated by 9 to 15 seconds of rest. The face
does not track the pointer or analyse the desktop.

- **Asleep:** straight closed eye beams and a still, dim silhouette after settling.
- **Idle:** soft breathing, a straight mask seam and occasional blinks and glances.
- **Listening:** receptive eyes and a close-fitting amber echo on a two-second cycle.
- **Thinking:** pupils look gently upwards while the flowing beam highlights intensify.
- **Speaking:** the mouth seam opens into a small, smoothly tapered waveform. It indicates
  the speaking state without measuring or recording audio.
- **Dictation:** a close-fitting coral outline breathes during recording; processing
  combines that outline with the thinking expression.

Animation follows monotonic elapsed time, with smooth activation and state
blends independent of frame rate. Each frame does a bounded amount of work,
including after a long event-loop stall. Hidden faces stop their animation
timer and observe the latest state immediately when shown. Visible resting
faces use a lower refresh rate, with a 250 ms state check when fully asleep.
`scripts/capture_face_preview.py` renders the actual widget on light and dark
backgrounds using isolated in-memory state and a fixed clock.

**Face state follows the daemon lifecycle**: the face animates from states written by the daemon (`JarvisStateManager`, file-backed for cross-process use). Whenever the daemon goes down — the tray's Turn Off / Turn On control, an unexpected exit, or the setup wizard pausing it — the tray resets the face to `ASLEEP` so it never looks awake while no daemon is running. Starting the daemon lets the daemon's own state writes take over again.

### Face context menu

Right-clicking the face opens a themed, opaque menu with a Hide Face action
and every tray action, in tray order with the same separators. The actions are
shared with the tray, so status labels, enabled states, callbacks and
platform-specific recovery controls stay consistent while either menu is open.
The popup uses the desktop's dark surface, amber selection and muted disabled
items. Long menus scroll in one column within the available screen instead of
spreading into clipped columns. The face retains its transparent background and non-activating presence.

### Rejected speech

Low-confidence transcription is a listener diagnostic, not evidence of an
addressed user request. It does not produce face text, reserve subtitle space,
change face state, raise the window or trigger TTS. The face contains only its
animation; rejected segments remain filtered and logged by the listener.

### macOS tray event safety

The desktop installs a guard on Qt Cocoa tray activation callbacks after creating `QApplication` and before showing a tray icon. Non-mouse and missing AppKit events do not reach Qt's `clickCount` access. Ordinary mouse events retain the native activation reason and menu handling. Native implementation pointers are captured before replacement so repeated installation cannot recursively call the guard. The guard affects only Qt's tray delegate within the desktop process; it does not modify AppKit event classes, capture keyboard input, or post system events. If native guard installation is unavailable, the desktop records a diagnostic.

### Tray Menu: GPU Library Recovery (Windows)

`cuda_recovery.py` exposes the `🎮 Reinstall GPU libraries` action. The tray adds it only when running on Windows, an NVIDIA driver is detected (`%SystemRoot%\System32\nvcuda.dll` exists), and the bundled `install_cuda.ps1` script is on disk. Clicking it confirms with the user, then re-runs `install_cuda.ps1` via `ShellExecuteW` with the `runas` verb so UAC elevates the process before it writes into `Program Files\Jarvis\cuda`. This is the only user-facing recovery path when the original Inno Setup install of cuBLAS/cuDNN fails — the installer's own task fires once per install and the script's marker file used to make subsequent reinstalls skip the CUDA step. The runtime probe in `jarvis.listening.listener._print_cuda_unavailable_hint` points users at this action by name when it falls back to CPU.

The Inno Setup script also runs a `VerifyCudaInstall` hook after the CUDA download task completes. The hook checks for the `.cuda_installed` marker (which `install_cuda.ps1` only writes after every expected DLL is present and SHA-verified) and surfaces a `MsgBox` pointing at `{app}\cuda\install.log` and the tray recovery action when the marker is missing. This is what makes a hidden install failure visible to the user instead of letting the installer report success on a half-installed CUDA tree.

### DictationHistoryWindow Behaviour

- **Backing store**: File-backed via `DictationHistory` (`src/jarvis/dictation/history.py`); entries are newest-first with `id`, `text`, `timestamp`, `duration`. Disk is the source of truth — the window must not assume its in-memory instance is authoritative. Adding or deleting an entry reads the current disk contents before applying that change. Deleting a cached entry preserves external additions and deletions, and returns false if the requested ID is already absent.
- **Unavailable history**: Mutations require a readable JSON list. Read errors, invalid JSON and an unknown top-level shape raise `HistoryUpdateError` before any replacement, preserving saved bytes and the cached snapshot. A missing file or a valid empty list can accept a new entry. Initial unavailable history is presented as empty without rewriting it; failed refreshes retain the last valid cached view. Failed writes restore the snapshot read for that transaction, without relying on another read after the failure.
- **Literal dictation text**: Cards display saved text as plain text, including markup and image-like tags. Saved input cannot request rich-text formatting or image resources; copy actions retain the original text.
- **Record validity**: History reads and publication require object entries with non-empty text IDs and UTF-8 encodable text. Timestamp and duration metadata, when present, are finite numbers rather than booleans; timestamps must be representable by the local datetime renderer. Missing legacy metadata retains the renderer's zero defaults, and extra fields remain literal. Invalid records reject the complete update rather than being filtered, repaired or coerced; cached valid entries and saved bytes remain intact.
- **Complete saved history**: Writes serialise into a private temporary file beside the history file and publish it with an atomic replacement after closing it. An incomplete write or failed replacement leaves the saved history intact. Temporary files are removed after success or handled write failures. A shared sidecar file lock serialises each complete read-modify-write across desktop and daemon processes. Background writes wait at most two seconds for native ownership before taking the instance lock. Foreground Delete and Clear operations acquire both locks without waiting. Busy foreground actions show the retry message and retain the displayed cards without reading the locked history. Clear confirmation uses the displayed cards, so it does not wait for a background writer. Unavailable or failed mutations raise `HistoryUpdateError`; the window shows a retry message, and the engine does not publish a successful-history callback. The sidecar remains separate from the replaced JSON file.
- **Hidden windows are inert**: Signals from the dictation engine must not mutate the widget tree while the window is hidden; pending entries are surfaced on next open instead. The engine persists entries regardless, so no data is lost.
- **On show, reload from disk and rebuild**: The window reads disk state on every show, because the daemon may be in a separate process (subprocess mode) or may have recorded entries while the window was hidden (bundled mode). In-memory state alone is not trusted.
- **While visible, poll for external writes**: A short interval timer watches the history file's mtime and reloads on change so subprocess-mode dictations appear without requiring a re-open.
- **Rebuilds replace the container**: `_reload()` builds a fresh list container and installs it into the scroll area via `takeWidget()` + `setWidget()`; the previous container is hidden and `deleteLater()`'d. This atomic swap sidesteps every class of orphan-during-paint issue that surgical layout edits invite.
- **Reload deferred off showEvent**: `showEvent` schedules the rebuild via `QTimer.singleShot(0, ...)` rather than mutating the widget tree inline, so the first paint pass sees a stable tree.
- **No emoji codepoints in `strftime` format strings**: On Windows with the bundled Python 3.11, `datetime.strftime` routes through the C locale encoder and raises `UnicodeEncodeError` on non-BMP codepoints (e.g. 📅). When that exception escapes a Qt slot invocation, Qt6Core triggers a fast-fail (0xc0000409) and the whole app dies. Build timestamp labels by interpolating emoji outside `strftime`.

### LogViewerWindow Features

- Real-time log streaming from daemon
- Monospace font for readability (JetBrains Mono on macOS, Consolas elsewhere)
- **Report Issue button**: Opens a local composer asking what happened and, optionally, what should have happened. A short summary and reproduction steps live behind an optional extra-details control. The first description line supplies the issue title unless the user supplies a summary. Whitespace-only descriptions keep review disabled.
- A separate review step presents the description as readable text, without Markdown or configuration jargon. Troubleshooting details start collapsed and can be inspected or excluded together. Back preserves entered details. Copy and browser actions are available only after advancing to review. Nothing is submitted automatically.
- Known secrets, URL user information credentials and email addresses are scrubbed across all fields, metadata and logs. URL hosts, ports and paths remain available for diagnosis. User text is escaped before rich rendering, so it cannot introduce HTML, images or links. Troubleshooting details can still contain conversation text, which the review explains.
- Reports include a readable version/channel. Optional troubleshooting details include OS/architecture, a whitelist of configured provider, chat model and Whisper choices, and current download progress. Credentials, endpoint fields and the complete configuration are not included. Configured choices are not presented as observed runtime readiness. Logs retain bounded truncation preserving startup, fatal diagnostics and recent activity.
- Short reports open a pre-filled GitHub issue. Reports whose encoded browser link exceeds 8,000 characters explicitly offer to copy the prepared report and open GitHub for the user to paste it. Copying and browser transport use the same redacted report content represented by the review and optional troubleshooting panel. A browser failure keeps the composer and its contents open with copy guidance.
- Both pages have scroll viewports retaining usable field and preview sizes when extra details are revealed; navigation remains outside the scrolling area.

### Splash Screen

Animated loading screen shown during startup with:

- Pulsing orb animation (matches theme colors)
- Status text updates ("Checking Ollama...", "Starting daemon...")
- Frameless, centered, always-on-top

## Daemon Integration

The desktop app runs the Jarvis daemon in a **QThread** (bundled mode) or **subprocess** (development mode).

```
┌─────────────────────────────────────────┐
│           Desktop App (Main Thread)      │
│  ┌─────────────────────────────────┐    │
│  │         Qt Event Loop            │    │
│  │  - Tray icon interactions        │    │
│  │  - Window management             │    │
│  │  - Signal/slot communication     │    │
│  └─────────────────────────────────┘    │
│                   │                      │
│                   │ signals              │
│                   ▼                      │
│  ┌─────────────────────────────────┐    │
│  │      DaemonThread (QThread)      │    │
│  │  - Runs jarvis.daemon.main()     │    │
│  │  - Captures stdout/stderr        │    │
│  │  - Emits logs to LogViewer       │    │
│  └─────────────────────────────────┘    │
└─────────────────────────────────────────┘
```

### Threading: worker QThreads never die while running

All long-lived worker QThreads in the desktop app inherit `KeepAliveWorker`
(`src/desktop_app/qt_worker.py`): `DaemonThread`, `SetupCheckWorker`,
`_LLMReachWorker`, `ServerCheckWorker` (app.py), `DownloadWorker` and every setup-wizard
worker. The class keeps each started worker referenced in a class-level
registry until its OS thread has fully finished (released via the built-in
`finished` signal). Dropping the last Python reference to a winding-down
QThread — for example from a completion slot that clears the attribute
holding it — destroys a running QThread and Qt aborts the whole app with
"Fatal Python error: Aborted" on the main thread (#584/#575/#576; the
setup-wizard crash class #509/#407/#239). Because of this, worker
subclasses must never shadow the built-in `finished` signal — custom
completion signals use other names (`check_done`, `completed`, `done`).

`DaemonThread`'s `finished` slot (`_on_daemon_finished`) is connected with
`Qt.QueuedConnection`: the signal is emitted from the worker's OS thread,
and the slot mutates Qt UI state (menu actions, tray icon, face state), so
it must run on the main thread.

### Daemon ownership and shutdown

Starting is blocked while an owned thread or subprocess is alive, or while
Stop is processing Qt events. The core daemon also holds a per-user OS lock
across initialisation and cleanup (see `src/jarvis/daemon_lock.spec.md`).

A bundled shutdown that exhausts its wait retains the worker handle and
blocks replacement until that worker finishes. Its completion callback is
queued on the GUI thread and identifies the originating worker. A delayed
callback cannot reset a replacement daemon's UI or drop its handle. Stop
uses its captured worker reference while processing events; completion can
safely retire the tray's reference. Re-entrant Stop requests return without
starting another shutdown. The status timer also retires finished workers,
including those whose shutdown timed out.

### Daemon Callbacks

The desktop app registers callbacks with the daemon for:

- **Diary updates**: Shows DiaryUpdateDialog when session ends
- **Clean shutdown**: Ensures graceful exit with diary save

#### Bundled Mode (QThread)

In bundled mode, the daemon runs in the same process, so callbacks can be set directly via `set_diary_update_callbacks()`. The DiaryUpdateDialog receives:
- `on_chunks`: List of conversation chunks being summarized
- `on_token`: Streaming tokens as the diary is generated
- `on_status`: Status messages ("Writing diary entry...")
- `on_complete`: Completion signal (success/failure)

#### Subprocess Mode (Development)

In subprocess mode, the daemon runs as a separate process. IPC is achieved via stdout:
- **Diary updates**: Daemon emits JSON events prefixed with `__DIARY__:` (e.g., `__DIARY__:{"type":"token","data":"Hello"}`)
- **Chat events**: Daemon emits `__CHAT__:` events (start/complete/busy); the desktop app sends queries in via `__CHAT_QUERY__:` lines on the daemon's stdin, cancellation via a bare `__CHAT_CANCEL__` line, and rewind via `__CHAT_REWIND__:` lines (see `chat_window.spec.md`)
- Desktop app intercepts these lines from the log stream
- DiaryUpdateDialog's `process_log_line()` parses and emits signals
- Chat IPC lines are marshalled onto the Qt main thread via `ChatIpcSignals`, then `_on_chat_ipc_line()` forwards them to `ChatWindow.process_ipc_line()`
- When the daemon starts, stops, or a subprocess exits unexpectedly, the tray updates any open ChatWindow lifecycle banner and clears or refreshes its subprocess stdin submit function so the window never writes to a dead pipe.
- Same UI experience as bundled mode

Voice pause uses the core `set_voice_listening_paused` API in bundled mode.
Subprocess mode sends `__VOICE_PAUSE__:` JSON with a Boolean `paused` and unique
`request_id`; the daemon returns `__VOICE_STATUS__:` status data carrying the
same identity, availability and applied user-pause state. These protocol lines
are hidden from the activity log and marshalled onto the Qt main thread.
The tray changes its paused/resumed status only after a matching valid
acknowledgement. Pending requests disable the action. After ten seconds without
confirmation, or a broken pipe/unavailable capture, it reports an unknown voice
state and permits a fresh pause attempt. Late identities and events from another
daemon process cannot affect the current runtime. Shutdown disables the action;
a replacement daemon begins with unpaused capture. Pause is runtime state and is
not saved to configuration. The hardware capture stream remains warm while
assistant input is discarded; this control does not claim to release the device.

### Task Centre

The task centre is available only when `background_tasks_enabled` is true. The
switch defaults to false. Disabled startup creates no task window and hides its
tray action, including the face's shared menu. Saving Settings refreshes this
visibility; execution changes apply through the normal daemon restart. Disabled
submission cannot send task IPC or call the bundled task service.

The task centre is available from the tray menu and submits prompts to the
daemon's local task service. It displays queued, running, completed, failed,
and cancelled tasks with their result or error. In bundled mode it calls the
daemon service directly. In source mode it sends `TASK:` commands over the
existing daemon stdin pipe and consumes `__TASK__:` JSON events from the log
stream. The task centre does not create a second LLM or tool path.
Task frames use a dedicated Qt signal instead of the activity timeline, in
both bundled and source modes. Only standalone frames with typed task or
submission fields can update the window. Task details use a read-only plain-text viewport with scrolling, so long results
remain reachable without displacing submission and cancellation controls.
Unchanged result text retains its reading position and selection during task updates. The
window indexes rows by identity and retains active tasks plus the shared
terminal-history limit, ordered by recent updates.

A submitted draft stays visible and read-only until a matching admission
response arrives. Accepted submissions clear it; rejected submissions preserve
it and display the redacted error. After ten seconds without confirmation,
the editor becomes available with guidance to check existing tasks before
retrying. Stale acknowledgements cannot clear a newer draft.


## Theme System

All UI components use a consistent dark theme defined in `themes.py`:

```python
COLORS = {
    "bg_primary": "#09090b",      # Deep space black
    "bg_secondary": "#18181b",    # Slightly lighter
    "accent_primary": "#f59e0b",  # Amber
    "accent_secondary": "#fbbf24", # Lighter amber
    "text_primary": "#fafafa",    # White
    "text_secondary": "#a1a1aa",  # Muted
    ...
}
```

Components use `JARVIS_THEME_STYLESHEET` for consistent styling across all dialogs and windows.

## Update System

The desktop app includes an auto-update mechanism:

1. **Check**: Queries GitHub releases API for newer versions
2. **Notify**: Shows dialog with changelog and download option
3. **Download**: Downloads new installer with progress bar
4. **Install**: Platform-specific installation (see below)

Updates are only available in bundled mode (PyInstaller builds).

### Platform-Specific Update Installation

| Platform | Strategy |
|----------|----------|
| **macOS** | Extracts the update zip with `ditto -x -k` (Python's `zipfile` drops the symlinks Qt/Qt WebEngine frameworks rely on, producing a bundle macOS refuses to launch with "Jarvis.app can't be opened"; the release workflow creates the zip with the matching `ditto -c -k --keepParent`). Falls back to `zipfile.extractall` only when `/usr/bin/ditto` is missing — i.e. unit tests on Linux CI; production macOS always ships ditto, so the fallback never runs in the field. Then creates a shell script that waits for the current process (by PID via `kill -0`) to exit, moves the old `.app` aside to `Jarvis.app.backup` (one-generation rollback), moves the new bundle in, strips `com.apple.quarantine` so Gatekeeper doesn't re-prompt on unsigned builds, re-registers the swapped bundle with `lsregister -f` (LaunchServices caches the old inode across the `mv` and a bare `open` silently no-ops otherwise), relaunches with `open -n`, and falls back to execing the bundle's inner binary via `nohup` if `open` fails. Script output is captured to `~/Library/Logs/Jarvis/updater.log` (size-capped) so detached failures leave a diagnostic trail. The executable name is read from the new bundle's `CFBundleExecutable`, not hardcoded. No Finder/AppleScript automation. Pattern mirrors Squirrel.Mac's `ShipIt` helper. |
| **Windows** | Creates a batch script that waits for the current process (by PID via `tasklist`) to exit, then runs the Inno Setup installer with `/SILENT` so the installer's own progress window provides visual feedback during install, then relaunches the upgraded exe. Rollback is handled by Inno Setup's own in-session rollback + retained uninstaller data. |
| **Linux** | Creates a shell script that waits for the current process (by PID via `kill -0`) to exit, moves the old directory to `Jarvis.backup` for rollback, moves the new directory in, and relaunches |

Linux tar extraction explicitly uses the standard library's `data` filter,
confining entries and link targets to staging and refusing special files.
The payload root must be a real `Jarvis` directory. Rejected or failed staging
is removed without launching the installation script; contained library links
and executable permissions remain usable.

Update download cancellation (Cancel, window close or Escape) leaves the GUI
responsive while the current network operation finishes. The dialog shows
cancellation progress and closes after its worker has finished; only then is
its staging directory removed. Cancelled downloads ignore queued progress,
errors, completion and deferred installation callbacks. HTTP responses are
closed on success, failure and cancellation. After successful installer
handoff, the downloaded archive is removed while the installer retains its
separate extracted staging. The restart completes; window close and Escape
cannot cancel it.

### Update Flow (Windows/Linux)

```mermaid
sequenceDiagram
    participant App as Current App
    participant Batch as Batch Script
    participant New as New App

    App->>App: Download update zip
    App->>App: Save diary (pre-install callback)
    App->>App: Extract to temp dir
    App->>App: Create batch script (with current PID)
    App->>App: Save asset ID to track update
    App->>Batch: Launch batch script
    App->>App: Exit quickly (diary already saved)
    Batch->>Batch: Wait for PID to exit (tasklist loop)
    Batch->>Batch: Delete old executable
    Batch->>Batch: Move new executable in place
    Batch->>New: Launch new app
    Batch->>Batch: Clean up temp directory
```

### Important Notes

- **Diary is saved before update installation**: The `pre_install_callback` mechanism ensures the diary is saved before the update process begins, so no data is lost
- **Commit-based detection (develop)**: For develop channel updates (where the release version stays "latest"), the installed build's commit — stamped as `dev-<sha>` in `_version.py` by CI (`dev-<full sha>`) or `scripts/build_installer.*` (`dev-<7-hex sha>`) — is compared against the commit the latest release was built from (`**Commit**: <sha>` in the release body, added by `release.yml`). Only a mismatched commit shows the update prompt, so a fresh install from the release page or a CI re-upload of the same commit no longer triggers it. When either side can't be determined (e.g. a `dev-local` source run, or a release published without the commit stamp), the updater falls back to tracking the GitHub asset ID
- **Robust Windows update**: The batch script waits for the actual process to exit (by PID) rather than using a fixed timeout, ensuring the update doesn't fail due to slow shutdown
- **Visible Windows install progress**: The Inno Setup installer runs with `/SILENT` (not `/VERYSILENT`) so its own progress window is visible while the install runs — bridging the gap between the download dialog closing and the new app launching, which would otherwise look like a hang
- **Quarantine stripping (macOS)**: The shell script runs `xattr -dr com.apple.quarantine` on the newly-installed bundle. Builds are unsigned (ad-hoc signing breaks Qt WebEngine's symlinks — see `release.yml`), so without this step Gatekeeper may re-trigger the "unidentified developer" prompt on every update
- **One-generation rollback (macOS, Linux)**: The previous `.app` / directory is moved aside to `<name>.backup` rather than deleted outright, so a user can restore the prior version manually if the new one fails to launch. The backup from the previous update is cleared before creating a new one, so at most one backup exists on disk at a time. This is a simplified version of Squirrel's versioned-folder rollback — enough safety for a single-bundle install, without the architectural overhead

## Memory Viewer

A Flask-based web interface for browsing conversation history:

- Runs on `localhost:5050`
- Every viewer route rejects non-loopback Host headers and browser requests from another origin before accessing memory stores. Only `localhost`, `127.0.0.1` and `::1` are accepted; Origin and Referer metadata, when present, must match the viewer's scheme, host and port. Cross-site Fetch Metadata is rejected. Direct local navigation remains available without browser metadata.
- **Bundled mode**: Flask runs in a daemon thread
- **Development mode**: Flask runs as subprocess
- Opens in embedded QWebEngineView or the system browser (macOS bundle, unavailable or failed WebEngine). Browser mode opens directly without showing or focusing a native placeholder window.
- Browser and server opening failures display actionable feedback; closing an embedded viewer keeps the server available until app quit.
- Viewer typography uses system fonts. Styling and static resources are local or inline, with no third-party font or stylesheet requests when opening the viewer.
- Meal descriptions display as literal text, including markup-like content. Saved descriptions cannot introduce HTML elements, resource requests or event handlers.
- Maintenance progress rows display streamed dates, node names and error details as literal text. Each row is appended without reparsing existing rows as HTML, and the log follows its latest entry.

## Error Handling

### Crash Detection

1. On startup, creates a `.crash_marker` file
2. On clean exit, removes the marker
3. On next startup, if marker exists → previous session crashed
4. Offers to submit crash report to GitHub Issues

### Crash Reports Carry the Native Stack (macOS)

"Fatal Python error: Aborted" crashes are C-level aborts whose native
stack faulthandler cannot capture — it only dumps Python frames, which for
the abort family (#584/#575/#576) shows nothing but the main thread parked
in `app.exec()`. On macOS the OS still writes a full report with native
frames to `~/Library/Logs/DiagnosticReports/Jarvis-*.ips`. On the next
launch, `collect_macos_crash_report()` finds the newest readable report with
a valid thread payload newer than the previous crash log, skipping incomplete
or unusable files, and appends its exception type, termination
indicator and the crashed thread's top native frames to the crash-dialog
content and the report-issue body, so these aborts become diagnosable.

### Fallbacks

- **No Ollama**: Shows setup wizard or auto-starts
- **No WebEngine**: Opens memory viewer in system browser
- **Model not supported**: Warning dialog with option to change
- **Update failed**: Error dialog with details

## Platform-Specific Behavior

| Feature | macOS | Windows | Linux |
|---------|-------|---------|-------|
| Tray icon | Native menu bar | System tray | System tray |
| Ollama start | `open -a Ollama` | `ollama serve` (hidden) | `ollama serve` |
| Crash logs | `~/Library/Logs/Jarvis` | `%LOCALAPPDATA%\Jarvis` | `~/.jarvis` |
| Memory viewer | System browser* | Embedded WebEngine | Embedded WebEngine |

*macOS bundled apps use system browser due to QtWebEngine sandbox issues.

## File Locations

| File | macOS | Windows | Linux |
|------|-------|---------|-------|
| Config | `~/.config/jarvis/` | `%APPDATA%\jarvis\` | `~/.config/jarvis/` |
| Database | `~/.local/share/jarvis/` | `%LOCALAPPDATA%\jarvis\` | `~/.local/share/jarvis/` |
| Crash logs | `~/Library/Logs/Jarvis/` | `%LOCALAPPDATA%\Jarvis\` | `~/.jarvis/` |
| Instance lock | `~/Library/Application Support/Jarvis/` | `%LOCALAPPDATA%\Jarvis\` | `~/.jarvis/` |

## Linux release packaging

The x64 release build uses Ubuntu 24.04. Packaging checks the glibc
requirements of each bundled ELF file against the build baseline of 2.39.

## Dictation packaging

- Linux desktop builds explicitly include the `pynput` Xorg backends so the
  build can collect them without an active X11 display.

## Speech packaging

- Frozen Linux builds use normal system lookup for PortAudio, with the bundled
  library as a fallback when ALSA configuration is available.
- Desktop builds include faster-whisper's local speech detector assets. The installed engine's Turbo capability remains available in the frozen executable.
- The speech runtime uses faster-whisper 1.2.1 with PyAV 11 or 12. Recognition and speech detection run locally.

- macOS arm64 desktop builds include the MLX Whisper backend, its tokeniser/audio assets, native MLX libraries and `mlx/lib/mlx.metallib`. SciPy remains available for word alignment.
- The MLX namespace is collected explicitly rather than recursively, and the optional PyTorch Whisper implementation is excluded from collection. Numba uses the PyInstaller dependency hook.
- A missing Metal shader library stops the arm64 build. Intel Mac, Windows and Linux builds do not collect the Apple backend.


## Memory Viewer Database Ownership

The diary-to-graph import stream owns its temporary diary connection. It closes
that connection after a complete or empty import, an early read or graph failure,
and when the client closes the stream before completion. The shared graph store
retains its separate viewer lifetime. Per-summary failures remain isolated so
the stream can continue processing later entries.

## Countdown alarms

Typed local timer events open one reusable alarm dialogue. Timer labels render
as plain text. Dismiss, window close, Escape, a daemon stop event or the shared
maximum alarm duration stops local audio. The packaged desktop includes its
local alarm sound. Countdown ownership and speech remain in the core daemon.

Alarm dispatch requires a column-zero event with the process capability shared
with its owned daemon. Other log text, including multi-line conversational
data, cannot supply an alarm action.
