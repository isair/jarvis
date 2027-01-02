<div align="center">

# Jarvis

### Your intelligence. Your hardware.

A private, local-first AI assistant from [Ilyssa Software](https://ilyssa.software/#jarvis).<br>
Talk naturally, as if Jarvis were a third person in the room.

**Voice-first · Local AI · Personal memory · No subscription**

[**Download Jarvis →**](https://github.com/ilyssa-software/jarvis/releases) &nbsp; · &nbsp; [Website](https://ilyssa-software.github.io/jarvis/) &nbsp; · &nbsp; [Get started](#quick-install) &nbsp; · &nbsp; [Explore the app](#inside-jarvis) &nbsp; · &nbsp; [Support the project](#support)

</div>

---

## An assistant that lives with you, not in the cloud

Jarvis is built to be part of the conversation. Talk through an idea, discuss plans with a friend, then ask “Jarvis, what do you think?” While listening, it keeps a short, temporary rolling transcript of nearby speech so it can join an ongoing conversation using what was just discussed.

Address Jarvis by name anywhere in a sentence and follow up naturally. If Jarvis misses a short reply, say its name again. Speech recognition, language models and speech synthesis run on hardware you control.

Your diary and knowledge graph stay on your computer. Speech and chat models run locally when you use a local model server. Sensitive information is redacted before reaching model context or the saved diary. Web search, weather and connected tools use the network for those requests. If a search is blocked, Jarvis can check relevant sections of Wikipedia articles for a partial answer.

<p align="center">
  <img src="docs/img/face.png" alt="Jarvis's floating amber face, with no frame or background" width="420">
</p>

<p align="center"><sub>A voice, a face, and a place in the conversation.</sub></p>

## Quick Install

**1. Download the app.** Choose your platform from [GitHub Releases](https://github.com/ilyssa-software/jarvis/releases).

| Platform | Package | Open |
| :--- | :--- | :--- |
| macOS · Apple Silicon | `Jarvis-macOS-arm64.zip` | Extract, move to Applications, then right-click → Open |
| macOS · Intel | `Jarvis-macOS-x64.zip` | Extract, move to Applications, then right-click → Open |
| Windows · x64 | `Jarvis-Windows-x64.zip` | Extract, then run `Jarvis.exe` |
| Linux · x64 | `Jarvis-Linux-x64.tar.gz` | Extract, then run `./Jarvis/Jarvis` |

Linux x64 packages are built on Ubuntu 24.04.

**2. Choose your local models.** The setup wizard guides you through speech recognition and a model server. Use [Ollama](https://ollama.com/download), or connect an OpenAI-compatible server you already run, such as LM Studio, oMLX or llama.cpp.

**3. Make it yours.** Allow microphone access and let the first model downloads finish. When Jarvis reports that it is listening, try:

> “Jarvis, help me think through my day.”

Right-click the face or use the tray menu to open **Chat**. Text replies are silent.

<details>
<summary><strong>Hardware and model choices</strong></summary>

Memory needs depend on model size, quantisation, context length and speech recognition. Both Ollama and OpenAI-compatible setup show a memory budget; you can edit estimates for models served through an OpenAI-compatible endpoint. Smaller models trade capability for lower resource use.

| Starting point | Chat model |
| :--- | :--- |
| Smaller hardware | `qwen3.5:0.8b` |
| Constrained memory | `gemma4:e2b` |
| Default | `gemma4:e4b` |
| Larger local setup | `qwen3.8:27b` |

Budget memory for Whisper and, when different from chat, the fast model used for voice intent and tool routing. Apple Silicon uses unified memory; other GPUs use dedicated VRAM. Setup budgets chat and fast together alongside the selected Whisper model, using E2B for fast tasks when it fits or sharing E4B across both roles to save memory. Apple Silicon estimates reserve memory for macOS. Saved model choices are preserved, and insufficient memory shows CPU fallback guidance.

For an experimental 27B alternative, see the [Bonsai 2 local setup guide](docs/BONSAI.md).

</details>

## What you can do

- **A third person in the room.** Bring Jarvis into an ongoing conversation with friends, talk through a problem aloud, or ask it to weigh in on a decision. “Jarvis, what do you think?” draws on the recent discussion, not just that one sentence.
- **Remember beyond one session.** Ask about past conversations, preferences and plans. Browse your local diary and knowledge graph in the Memory Viewer.
- **Get things done.** Built-in tools cover web search, weather, time, screenshot OCR, file access, optional search across your text and Markdown folders, nutrition tracking, countdown timers (until Jarvis restarts) and optional location awareness.
- **Ask about the front window.** “Jarvis, which tab is selected?” [Optional Localdive integration](docs/CONFIGURATION.md#read-only-desktop-awareness) reads visible control labels and states with a local model. It cannot click, type or take screenshots.
- **Find a passage in TextEdit.** On macOS, [choose a phrase](docs/CONFIGURATION.md#textedit-navigation) to jump to a unique match in your open text document by voice or chat. Experimental and off by default.
- **Browse with Jarvis.** Ask Jarvis to follow links, search and fill forms in a separate Chromium profile. Take control at any time. See [browser setup](#chromium-browser).
- **Unlimited MCP tools, focused context.** Connect smart-home controls and other integrations. Jarvis selects relevant tools for each request and can discover more mid-conversation, keeping unused tools out of the reply context as your toolset grows.
- **[Local plugins](docs/CONFIGURATION.md#local-plugins).** Install a folder of skills in Settings and review each optional MCP server separately. To remove a server, select **Revoke access**, save and restart Jarvis.
- **Experimental local skills.** Reuse instructions from local `SKILL.md` packages in voice and text chat. Install one package, choose a bundled skill or add a library folder.
- **Dictate into other apps.** Hold a hotkey, speak, then release to paste locally transcribed text. See the [platform limitations](#known-limitations) first.
- **Type when you need to.** The companion chat shares your voice conversation and memory. Text replies are silent, and you can rewind a message in shared memory to regenerate from that point.
- **Optional background work.** Enable Background Tasks in Settings to queue work locally, follow results and cancel requests. Off by default.

### Bring Jarvis into the discussion

> **You:** We could have a picnic tomorrow.
>
> **A friend:** Depends on the weather. Should we plan something indoors instead?
>
> **You:** Jarvis, what do you think?

Jarvis can use the recent conversation to understand that you are asking about the weather for the picnic, rather than treating the last sentence as an isolated question. This is the experience it is built around. Personalised requests can also draw on saved conversation history when no external tools are needed. How reliably it understands the context depends on speech recognition and your chosen model; see the [evaluation results](EVALS.md).

## Inside Jarvis

Keep setup, activity and settings within reach.

### A guided start

Choose the runtime that fits your machine. Setup walks through local models, speech and optional capabilities without requiring you to edit a configuration file.

<p align="center">
  <img src="docs/img/setup-provider.png" alt="Current setup wizard with separate cards for Ollama and an OpenAI-compatible local server" width="900">
</p>

### Progress you can actually follow

The activity timeline keeps ordinary events readable. Downloads have a separate card with transferred bytes, percentage, speed and remaining time when the downloader provides them. Loading and warmup are distinct stages.

<p align="center">
  <img src="docs/img/logs.png" alt="Jarvis Logs showing a speech model download at 48 percent, transferred bytes, speed, remaining time and a yellow optional-location warning" width="900">
</p>

### Your setup, without the JSON

Choose models, tune speech recognition, configure tools and enable Low Power Mode from **Settings** in the tray menu.

<p align="center">
  <img src="docs/img/settings-window.png" alt="Jarvis Settings with a category sidebar and speech recognition controls" width="900">
</p>

### A quiet companion to voice

Open Chat for silent replies in the same conversation. **Pause Voice Listening** stops room transcription during meetings while chat and dictation stay available.

<p align="center">
  <img src="docs/img/chat-window.png" alt="Jarvis companion chat in its rounded graphite phone-style window, showing illustrative messages and an amber composer" width="480">
</p>

## Known limitations

Jarvis is developed primarily on macOS. Windows and Linux behaviour may differ. See the [evaluation results](EVALS.md) for tested capabilities.

- **Accuracy and speed depend on your models and hardware.** Smaller models can miss parts of complex requests, and slow speech recognition can drop utterances.
- **Built-in Chromium control is experimental.** Large pages, pop-ups and sites that require WebSockets or multiple tabs may fail. Verify important results on the site. A model can miss a step or misread a page.
- **Dictation is unavailable on macOS 26+** ([#172](https://github.com/ilyssa-software/jarvis/issues/172)). Linux dictation requires X11, with limited Wayland support.
- **Spoken “stop” can be mistaken for echo** while Jarvis is speaking ([#24](https://github.com/ilyssa-software/jarvis/issues/24)).
- **No mobile app** is available ([#17](https://github.com/ilyssa-software/jarvis/issues/17)).

## Configuration

Whisper Medium is the default for voice and dictation. On Apple Silicon,
[experimental TinyASR](docs/CONFIGURATION.md#experimental-tinyasr) offers a smaller
local alternative for English, Russian and Ukrainian. It requires a separate build.

Most people can use **Settings** from the tray. If another editor changes a setting while the window is open, reopen Settings before saving. Advanced setups can edit `~/.config/jarvis/config.json`.

Make a sustained “shhh” sound to interrupt a spoken reply. Set `shush_detection_enabled` to `false` to turn off this shortcut. Spoken stop commands remain available.

Local skills are experimental and off by default. Models can skip required
reference reads. In **Settings → Skills**, enable **Local Skills**. Try the
bundled meeting brief or choose **Install SKILL.md** for a local package.
Save and restart Jarvis. [Uninstall keeps your files](docs/CONFIGURATION.md#skills). Only add instructions you trust. Search matches names and
description words; it does not translate between languages. Large instructions
need smaller reference files (12 KiB per file, 16 KiB loaded per reply). Skills
do not run scripts automatically or grant extra tool permissions. Their
instructions can influence which enabled tools Jarvis uses, including web search.

[**Open the configuration guide →**](docs/CONFIGURATION.md)

The guide covers local model servers, speech recognition, Low Power Mode, voices, dictation, location, MCP integrations and troubleshooting.

### Optional features after an update

The last setup page offers Chromium browsing and, on macOS, TextEdit navigation. If you already use Jarvis, a **New in Jarvis** window offers new options once without interrupting startup. Choose **Save choices** and restart to enable your selection, or **Keep current settings** to dismiss it. You can revisit both options in **Settings → Features**.

### Chromium browser

Choose **Enable Chromium Browser (experimental)** on the final desktop setup page,
or enable it later in **Settings → Features**, save and restart Jarvis.
Browsing is off by default. No MCP server or Node.js installation is needed.
Use a model on this computer. With **Web Search** enabled, ask in voice or
chat, for example “Go to Quotes to Scrape and tell me who wrote the first
quote on the second page.” Jarvis can look up the site and open it in
Chromium. You can also ask what a particular site says or give a public HTTPS
link directly. Jarvis can follow additional links on the same site to check
missing details or compare two entries, such as the release dates of two
books on Project Gutenberg. It can open a collapsed section to check
facts. If a connection fails before a read request is sent, Jarvis can
reconnect once without repeating your click. Long pages and sections
that fail to open can leave a request unanswered.

Site discovery sends a short query to DuckDuckGo. It can include a site
name and a product model from your request. If search fails or yields
no matching sites, Jarvis tries Brave Search if configured, then
[Mwmbl](https://github.com/mwmbl/mwmbl) without an API key. Jarvis can retry
a temporary Mwmbl failure once with the same query. Set
`JARVIS_MWMBL_URL` to a local server such as `http://127.0.0.1:8000`
or set it to an empty string to disable that fallback. With **Wikipedia
Fallback** enabled, Jarvis can check a matching English Wikipedia article
from the public index for an organisation’s homepage. This sends the
article title to Wikipedia. A local index stays local for this step.
If Jarvis cannot identify the site, share its public HTTPS link.
Search can still pick the wrong page. Check the address before approving anything, especially
when signed in. Jarvis asks before downloading Chromium if needed.
Jarvis checks public addresses through a temporary local proxy for each new
HTTPS connection, including redirects. Chromium handles TLS and cookies.
Websites receive normal browser requests.
Jarvis keeps site data in `~/.jarvis-chromium` and sends visible page text
to your configured local model. Your usual browser profile stays separate.
On Linux, if the system blocks Chromium’s sandbox, Jarvis can ask to use
an installed Google Chrome for that request. It keeps the sandbox enabled
and uses a separate `~/.jarvis-chromium-system` profile. If neither browser
can run sandboxed, browsing stops.

Jarvis navigates and fills ordinary fields automatically. It asks for
**Allow once** or **Deny** before actions it identifies as sensitive, such
as placing orders, sending messages or deleting data. Unclear actions and
non-GET form submissions also need approval. Sites can disguise effects
and models can misclassify them. Use trusted sites and check the results.
If the site refuses access or rate limits Jarvis, you have 12 seconds
to choose **Take over**. Jarvis stops browsing. You can share another
public link from that site or paste the relevant text in a new request.

Choose **Take over** and wait for **You have control** before interacting. Visible password fields
trigger handover. **Finish** closes Chromium, as does the 15-minute handover
limit. Start a new request to continue. Only approve actions you understand.

### Dictation at a glance

| Platform | Default hotkey |
| :--- | :--- |
| Windows | Ctrl + Win |
| macOS, where supported | Ctrl + Option |
| Linux | Ctrl + Alt |

Hold to record and release to paste. Double-tap for hands-free recording. Optional filler-word removal, a custom dictionary and dictation history are available in Settings. macOS needs Accessibility permission; Linux requires X11, with limited Wayland support.

### Bring your own tools

Connect MCP servers for Home Assistant, GitHub, databases and more. Credentials and network access depend on the tools you choose. Review a server's permissions before enabling it.

[Integration examples and server settings →](docs/CONFIGURATION.md#mcp-integrations)

## Troubleshooting

- 🔇 **Speech output unavailable:** A voice-model or dependency failure disables speech output for the current run. Check the reason in Logs, correct the voice model settings or missing dependencies, then restart Jarvis.

- 🔊 **Piper download interruptions:** Connection resets and timeouts receive bounded retries. If they persist, check connectivity and restart Jarvis; completed voice files are retained. Certificate errors require correcting the trust configuration.

- 📥 **Whisper download failures:** Faster-whisper downloads have a five-minute limit. Restart Jarvis after a crash or timeout to resume the download and keep using cached models offline. For incomplete models, Logs names the required files that are missing or empty.
- 🎤 **Whisper cache errors:** Jarvis attempts one clean download recovery per startup. If it fails, check connectivity and free disk space, then follow the printed cache guidance and restart. Device fallbacks retain files downloaded during recovery.

- 💾 **Whisper cannot allocate memory:** Close other applications or choose a smaller Whisper model in Settings, then restart Jarvis.

<details>
<summary><strong>Selected or default microphone unavailable</strong></summary>

Device numbers can change when you connect or disconnect a display, headset or dock. If your saved microphone is missing or the number points to a playback device, Jarvis uses the system default microphone for listening and dictation. It logs the switch and keeps your saved choice. If the default is unavailable or silent, choose a working microphone under **Settings → Input Device** and restart Jarvis.

</details>

<details>
<summary><strong>Bluetooth microphone will not start</strong></summary>

Select the headset's microphone/input profile in Settings, not its playback device. Jarvis uses the selected input for listening and dictation, tries compatible mono, stereo and device-native capture formats, then converts multichannel input to mono for speech recognition. If that input is unavailable, select another microphone in Settings. If capture still fails, check that the microphone works in your system's recorder and share the error from Logs; Bluetooth driver/profile limitations can still prevent capture.

</details>

<details>
<summary><strong>Listening, but speech is not recognised</strong></summary>

Settings shows each microphone's audio API so you can distinguish same-named inputs. Check that the selected microphone works in your system's recorder. When reporting a problem, include the selected device, Capture format and Input signal lines from Logs after trying a spoken request. These show signal levels and counts without recording audio; enable voice debug for continuous diagnostics.

</details>

<details>
<summary><strong>Linux says Listening, but never hears speech</strong></summary>

Check Logs for missing-callback or silent-input warnings. Verify the recording source and mute state in PipeWire/PulseAudio, and select a microphone rather than an output monitor. Set `JARVIS_VOICE_DEBUG=1` for capture-level diagnostics. See the [troubleshooting guide](docs/CONFIGURATION.md#troubleshooting).

</details>

<details>
<summary><strong>Downloads look paused</strong></summary>

Open **Logs** from the tray. The progress card shows transfer details when available and elapsed waiting time when updates pause. After downloading, loading the model into memory is a separate step.

</details>

<details>
<summary><strong>Warmup passed, but a request timed out</strong></summary>

Ollama warmup, voice and chat share a context window with tool and memory helpers to avoid reloading models mid-reply. A short probe can still succeed when a full request times out. Voice intent detection has its own deadline. Check the limit in the log and your local server's response time.

</details>

<details>
<summary><strong>The Mac gets warm, or I want lower background usage</strong></summary>

Enable **Settings → Features → Low Power Mode**. It skips LLM startup warmup and shortens Ollama model residency while keeping speech recognition ready. The first model request after idle may take longer.

</details>

[More troubleshooting →](docs/CONFIGURATION.md#troubleshooting)

## For Developers

<details>
<summary><strong>Run from source</strong></summary>

Source installations require Python 3.11 or later.

```bash
git clone https://github.com/ilyssa-software/jarvis.git
cd jarvis

# macOS
bash scripts/run_macos.sh

# Windows (PowerShell, with Micromamba)
pwsh -ExecutionPolicy Bypass -File scripts\run_windows.ps1

# Linux
bash scripts/run_linux.sh
```

Running from source also enables Chatterbox TTS. Piper works in both packaged and source installations.

</details>

<details>
<summary><strong>Refresh the screenshots</strong></summary>

With the desktop dependencies installed in your Python environment:

```bash
PYTHONPATH=src python scripts/capture_readme_screenshots.py
```

The capture script uses the real widgets and illustrative data, isolates configuration in a temporary directory, and blocks network connections and background workers. It does not launch the daemon or use personal conversations. Keep screenshots on separate rows at readable widths.

</details>

[Evaluation results](EVALS.md) · [Report a bug](https://github.com/ilyssa-software/jarvis/issues) · [Contribute](https://github.com/ilyssa-software/jarvis/pulls)

## Privacy & Storage

Local AI is the default, not a paid upgrade. No cloud AI service is required.

- **Local files:** browsing and edits stay inside your home directory. Optional document search reads only text and Markdown folders you explicitly enable.
- **Conversation memory:** stored locally under `~/.local/share/jarvis`.
- **Sensitive information:** redacted before model context and saved diary entries. The in-memory chat still shows what you typed.
- **Network boundaries:** model downloads, web tools and enabled integrations can make network requests. An external model endpoint receives the requests you send to it.

<details>
<summary><strong>Reduce optional network access</strong></summary>

Use a local model endpoint, download the required models first, disable web tools and leave MCP integrations empty. These settings turn off search and automatic location detection:

```json
{
  "web_search_enabled": false,
  "wikipedia_fallback_enabled": false,
  "brave_search_api_key": "",
  "mcps": {},
  "location_auto_detect": false,
  "location_cgnat_resolve_public_ip": false,
  "location_enabled": false
}
```

These options are not a network firewall. Other online tools and app update checks may still use the network; enforce network restrictions separately if required.

</details>

## Support

Jarvis is [free for non-commercial use](LICENSE). [Enquire about a commercial licence](mailto:baris@writeme.com?subject=Jarvis%20commercial%20licence).

If it earns a place on your desktop, help keep it growing.

[**Sponsor on GitHub**](https://github.com/sponsors/isair) · [Buy a coffee](https://ko-fi.com/isair) · [Join the discussion](https://github.com/ilyssa-software/jarvis/discussions)
