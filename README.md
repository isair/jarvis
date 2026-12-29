<div align="center">

# Jarvis

### Your intelligence. Your hardware.

A private, local-first AI assistant with voice and text chat.<br>
Talk naturally, as if Jarvis were a third person in the room.

**Voice-first · Local AI · Personal memory · No subscription**

[**Download Jarvis →**](https://github.com/isair/jarvis/releases) &nbsp; · &nbsp; [Website](https://barissencan.com/jarvis/) &nbsp; · &nbsp; [Get started](#quick-install) &nbsp; · &nbsp; [Explore the app](#inside-jarvis) &nbsp; · &nbsp; [Support the project](#support)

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

**1. Download the app.** Choose your platform from [GitHub Releases](https://github.com/isair/jarvis/releases).

| Platform | Package | Open |
| :--- | :--- | :--- |
| macOS · Apple Silicon | `Jarvis-macOS-arm64.zip` | Extract, move to Applications, then right-click → Open |
| macOS · Intel | `Jarvis-macOS-x64.zip` | Extract, move to Applications, then right-click → Open |
| Windows · x64 | `Jarvis-Windows-x64.zip` | Extract, then run `Jarvis.exe` |
| Linux · x64 | `Jarvis-Linux-x64.tar.gz` | Extract, then run `./Jarvis/Jarvis` |

Linux x64 packages are built on Ubuntu 24.04.

**2. Choose your local models.** Jarvis uses exactly one chat model: `qwen3-0.6b` on [LM Studio](https://lmstudio.ai). Start LM Studio's local server on `http://127.0.0.1:1234/v1`, load that model, and leave the default settings. Speech recognition uses Vosk via Home Assistant Wyoming and TTS uses Home Assistant Pico; neither runs a model on the PC. Simple system commands are handled deterministically and never call LM Studio. Embeddings are optional and off by default.

**3. Configure your servers.** Copy `config.example.json` to `~/.config/jarvis/config.json` and fill in your LM Studio (or Ollama) URL, model, STT host/port and Home Assistant TTS details. Your personal config is never overwritten by updates.

**4. Make it yours.** Allow microphone access and let the first model downloads finish. When Jarvis reports that it is listening, try:

> “Jarvis, help me think through my day.”

Right-click the face or use the tray menu to open **Chat**. Text replies are silent.

<details>
<summary><strong>Hardware and model choices</strong></summary>

Memory needs depend on model size, quantisation, context length and speech recognition. There is one chat model and no separate fast/intent model, so setup budgets only that model plus Whisper (and optional embeddings if you enable them). Apple Silicon uses unified memory; other GPUs use dedicated VRAM. Saved model choices are preserved, and insufficient memory shows CPU fallback guidance.

| Role | Model |
| :--- | :--- |
| Chat / planning / replies | `qwen3-0.6b` on LM Studio |
| Voice intent / tool routing | deterministic local code (no model) |
| Embeddings (optional) | `nomic-embed-text`, disabled by default |
| Speech recognition | Vosk on Home Assistant/Pi |
| Speech synthesis | Home Assistant Pico TTS on the Pi |

</details>

## What you can do

- **A third person in the room.** Bring Jarvis into an ongoing conversation with friends, talk through a problem aloud, or ask it to weigh in on a decision. “Jarvis, what do you think?” draws on the recent discussion, not just that one sentence.
- **Remember beyond one session.** Ask about past conversations, preferences and plans. Browse your local diary and knowledge graph in the Memory Viewer.
- **Get things done.** Built-in tools cover web search, weather, time, screenshot OCR, file access, optional search across your text and Markdown folders, nutrition tracking, countdown timers (until Jarvis restarts) and optional location awareness.
- **Know your machine.** Ask for CPU and GPU details, disk or partition usage, network addresses and throughput, OS/kernel/Plasma version, uptime, battery, running services or installed apps. Common system questions are answered locally without involving the chat model.
- **Unlimited MCP tools, focused context.** Connect browser automation, smart-home controls and other integrations. Jarvis selects relevant tools for each request and can discover more mid-conversation, keeping unused tools out of the reply context as your toolset grows.
- **Experimental local skills.** Reuse instructions from local `SKILL.md` packages in voice and text chat. Add a library of any size; Jarvis searches descriptions and loads relevant instructions and references within a bounded reply context.
- **Dictate into other apps.** Hold a hotkey, speak, then release to paste locally transcribed text. See the [platform limitations](#known-limitations) first.
- **Type when you need to.** The companion chat shares your voice conversation and memory. Text replies are silent, and you can rewind a sent message to regenerate from that point.
- **See Jarvis work in your desktop.** A system-wide voice HUD appears at the centre of the monitor that contains the pointer while push-to-talk is active. It shows LISTENING, PROCESSING and SPEAKING, follows the real end of playback, and never steals focus or blocks mouse clicks.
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

The Logs window keeps ordinary events readable. Downloads have a separate card with transferred bytes, percentage, speed and remaining time when the downloader provides them. Loading and warmup are distinct stages.

The desktop HUD keeps the AI core central with four compact status cards, a live CPU/RAM/GPU/disk/network strip and a performance strip for the latest completed request. It shows answer time, first spoken word, total response, total request and the STT, LLM, TTS and playback stages, plus last-20 averages. A missing or failed component turns the core and its status label to ERROR instead of showing a stale or invented value. **Details** opens component timings, recent requests and the JSONL log; the HUD does not render transcripts or an activity timeline.

<p align="center">
  <img src="docs/img/logs.png" alt="Jarvis Logs showing a speech model download at 48 percent, transferred bytes, speed, remaining time and a yellow optional-location warning" width="900">
</p>

### Your setup, without the JSON

Choose models, tune speech recognition, configure tools and enable Low Power Mode from **Settings** in the tray menu.

<p align="center">
  <img src="docs/img/settings-window.png" alt="Jarvis Settings with a category sidebar and speech recognition controls" width="900">
</p>

### Peripheral lighting (OpenRGB)

Jarvis can drive RGB keyboards and mice through OpenRGB's official local SDK. Enable **OpenRGB Integration** in **Settings → Features**, set the host and port (defaults `127.0.0.1` and `6742`), and start OpenRGB with its server enabled. Jarvis detects devices by their real names and uses the active Jarvis core theme for colour; SPEAKING follows the actual TTS audio, THINKING and LISTENING use their own effects, IDLE breathes, and ERROR is solid red before returning to the previous state when Jarvis shuts down.

The RGB status row shows the connection, device count, active state, base colour and errors. Use the test-colour button to preview a colour and the reconnect button to re-detect devices after OpenRGB restarts. RGB is optional: if OpenRGB is unavailable, Jarvis continues without it, and lighting never blocks the interface, audio or push-to-talk. Support depends on OpenRGB and the device firmware; Jarvis does not install udev rules or change saved device profiles.

When OpenRGB Integration is enabled and no server is listening on `127.0.0.1:6742`, Jarvis starts the installed Flatpak server automatically in the background (`flatpak run org.openrgb.OpenRGB --server`) without a terminal window or root. It waits for the TCP port with a bounded timeout and only then connects. If a server is already running, Jarvis uses it as external and does not stop it when Jarvis exits. If Jarvis started the server, it stops that server on normal shutdown (SIGTERM, then a bounded force kill only if needed). If Flatpak/OpenRGB is unavailable or the server never becomes ready, Jarvis still starts; RGB status shows OFFLINE/ERROR and lighting is skipped. The existing effects, states and core-colour behaviour are unchanged.

Run the read-only diagnostic to see exactly what the SDK server exposes:

```bash
PYTHONPATH=src .venv/bin/python scripts/diagnose_openrgb.py --host 127.0.0.1 --port 6742
```

It prints the device count and each device's manufacturer, zones, LED count and supported modes. It exits 0 when both target devices are present, 2 when a target is missing, and 1 when the server is unreachable. It never writes colors or changes profiles.

<details>
<summary>OpenRGB sees only the GPU or not the keyboard/mouse</summary>

The Flatpak grants `devices=all`, but the host user and the sandbox still need udev access to the USB/HID nodes. OpenRGB 1.1's generated rules do not include the ROCCAT `1e7d:2e2c` or HyperX `0951:16be` devices, so the official rules alone may not be enough. Jarvis does not install udev rules. If you want to add them, run these commands yourself (they require sudo):

```bash
sudo mkdir -p /etc/udev/rules.d
sudo sh -c 'flatpak run org.openrgb.OpenRGB --print-udev-rules > /etc/udev/rules.d/60-openrgb.rules'
sudo tee /etc/udev/rules.d/99-openrgb-target-devices.rules >/dev/null <<'EOF'
# Jarvis/OpenRGB: HyperX Alloy Elite RGB and ROCCAT Kone AIMO 16K
SUBSYSTEMS=="usb|hidraw", ATTRS{idVendor}=="0951", ATTRS{idProduct}=="16be", TAG+="uaccess"
SUBSYSTEMS=="usb|hidraw", ATTRS{idVendor}=="1e7d", ATTRS{idProduct}=="2e2c", TAG+="uaccess"
EOF
sudo udevadm control --reload-rules
sudo udevadm trigger
```

Then reconnect the devices (or reboot), restart OpenRGB with `flatpak run org.openrgb.OpenRGB --server` or the GUI's server setting, and run the diagnostic again. If the devices still do not appear, check that `flatpak info --show-permissions org.openrgb.OpenRGB` includes `devices=all`, that `lsusb` shows both devices, and that `/dev/hidraw*` and `/dev/bus/usb/...` have an ACL or group permission for your user. A root-owned node without an ACL means the udev rule did not apply. Jarvis remains optional and continues without the target devices if they stay unavailable.
</details>

### A quiet companion to voice

Open Chat for silent replies in the same conversation. **Pause Voice Listening** stops room transcription during meetings while chat and dictation stay available.

<p align="center">
  <img src="docs/img/chat-window.png" alt="Jarvis companion chat in its rounded graphite phone-style window, showing illustrative messages and an amber composer" width="480">
</p>

### Voice HUD

When push-to-talk is active, Jarvis can show a system-wide overlay in the middle of the monitor that contains the pointer. The overlay is frameless, stays on top while active, does not accept focus and, on X11/KDE Plasma, lets mouse clicks pass through to the desktop. It shows a small animated AI core and one of three states: LISTENING while the microphone is open, PROCESSING while the request is transcribed or handled, and SPEAKING while audio is played. It hides as soon as playback finishes, not after a guessed duration.

The HUD is independent of the main Jarvis window, dashboard and chat window. It uses the existing push-to-talk key, speech recognition and TTS pipeline; it does not add a second hotkey, microphone or audio output. The tray menu has a checkable **Voice HUD** entry to turn it off without changing the voice setup. The setting is `voice_hud_enabled` (default `true`).

On X11/KDE Plasma the overlay is full-screen and click-through. On Wayland, Qt clients cannot reliably create a full-screen click-through layer-shell surface, so Jarvis uses a compact, non-focusable window as a safe alternative. Check your compositor before relying on click-through behaviour there.

## Known limitations

Jarvis is developed primarily on macOS. Windows and Linux behaviour may differ. See the [evaluation results](EVALS.md) for tested capabilities.

- **Accuracy and speed depend on your models and hardware.** Smaller models can miss parts of complex requests, and slow speech recognition can drop utterances.
- **Dictation is unavailable on macOS 26+** ([#172](https://github.com/isair/jarvis/issues/172)). Linux dictation requires X11, with limited Wayland support.
- **Global push-to-talk keys depend on the session.** Global capture works on X11 and on Wayland sessions that expose a global keyboard API. Where it is unavailable, Jarvis uses the focused-window fallback; the global key will not trigger recording while Jarvis is unfocused or minimized in that mode.
- **Spoken “stop” can be mistaken for echo** while Jarvis is speaking ([#24](https://github.com/isair/jarvis/issues/24)).
- **No mobile app** is available ([#17](https://github.com/isair/jarvis/issues/17)).

## Configuration

Most people can use **Settings** from the tray. Advanced setups can edit `~/.config/jarvis/config.json`.

Make a sustained “shhh” sound to interrupt a spoken reply. Set `shush_detection_enabled` to `false` to turn off this shortcut. Spoken stop commands remain available.

Local skills are experimental and off by default. Models can skip required
reference reads. In Settings → Features, enable **Local Skills**
and add **Skill Library Folders** containing skill directories, each with a
`SKILL.md` file. Only add instructions you trust. Search matches names and
description words; it does not translate between languages. Large instructions
need smaller reference files (12 KiB per file, 16 KiB loaded per reply). Skills
do not run scripts automatically or grant extra tool permissions.

[**Open the configuration guide →**](docs/CONFIGURATION.md)

The guide covers local model servers, speech recognition, Low Power Mode, voices, dictation, location, MCP integrations and troubleshooting.

### Dictation at a glance

| Platform | Default hotkey |
| :--- | :--- |
| Windows | Ctrl + Win |
| macOS, where supported | Ctrl + Option |
| Linux | Ctrl + Alt |

Hold to record and release to paste. Double-tap for hands-free recording. Optional filler-word removal, a custom dictionary and dictation history are available in Settings. macOS needs Accessibility permission; Linux requires X11, with limited Wayland support.

### Bring your own tools

Connect MCP servers for browser automation, Home Assistant, GitHub, databases and more. Credentials and network access depend on the tools you choose. Review a server's permissions before enabling it.

[Integration examples and server settings →](docs/CONFIGURATION.md#mcp-integrations)

## Troubleshooting

- 🔇 **Speech output unavailable:** A voice-model or dependency failure disables speech output for the current run. Check the reason in Logs, correct the voice model settings or missing dependencies, then restart Jarvis.

- 🔊 **Piper download interruptions:** Connection resets and timeouts receive bounded retries. If they persist, check connectivity and restart Jarvis; completed voice files are retained. Certificate errors require correcting the trust configuration.

- 📥 **Whisper download failures:** Faster-whisper downloads have a five-minute limit. Restart Jarvis after a crash or timeout to resume the download and keep using cached models offline. For incomplete models, Logs names the required files that are missing or empty.
- 🎤 **Whisper cache errors:** Jarvis attempts one clean download recovery per startup. If it fails, check connectivity and free disk space, then follow the printed cache guidance and restart. Device fallbacks retain files downloaded during recovery.

- 💾 **Whisper cannot allocate memory:** Close other applications or choose a smaller Whisper model in Settings, then restart Jarvis.

<details>
<summary><strong>Selected or default microphone unavailable</strong></summary>

Device numbers can change when you connect or disconnect a display, headset or dock. If the saved number is missing or belongs to a playback device, Jarvis stops before recording. In Jarvis Settings, choose an available microphone or **System Default** under **Input Device**, then restart Jarvis. Check your system’s default recording input if you use **System Default**.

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
<summary><strong>The chat model is not loaded yet</strong></summary>

Jarvis has one chat model and does not warm it up at startup. LM Studio loads `qwen3-0.6b` on the first chat request; a cold load can take a few seconds. If LM Studio is stopped or the model is missing, Jarvis shows a clear error instead of a fake reply. Simple deterministic commands still work without the model.

</details>

<details>
<summary><strong>The Mac gets warm, or I want lower background usage</strong></summary>

Enable **Settings → Features → Low Power Mode**. It keeps speech recognition ready and avoids unnecessary background work; the single chat model still loads on demand. The first model request after idle may take longer.

</details>

[More troubleshooting →](docs/CONFIGURATION.md#troubleshooting)

## For Developers

<details>
<summary><strong>Run from source</strong></summary>

Source installations require Python 3.11 or later.

```bash
git clone https://github.com/isair/jarvis.git
cd jarvis

# macOS
bash scripts/run_macos.sh

# Windows (PowerShell, with Micromamba)
pwsh -ExecutionPolicy Bypass -File scripts\run_windows.ps1

# Linux
bash scripts/run_linux.sh
```

Running from source also enables Chatterbox TTS. Piper works in both packaged and source installations.

Home Assistant Pico TTS synthesizes audio on the Raspberry Pi/Home Assistant and downloads the MP3 for local playback. Playback uses `mpg123`; install it if needed (`sudo apt install mpg123` on Debian/Ubuntu). The token file and TTS entity are configured under Settings → Text-to-Speech.

</details>

<details>
<summary><strong>Refresh the screenshots</strong></summary>

With the desktop dependencies installed in your Python environment:

```bash
PYTHONPATH=src python scripts/capture_readme_screenshots.py
```

The capture script uses the real widgets and illustrative data, isolates configuration in a temporary directory, and blocks network connections and background workers. It does not launch the daemon or use personal conversations. Keep screenshots on separate rows at readable widths.

</details>

[Evaluation results](EVALS.md) · [Report a bug](https://github.com/isair/jarvis/issues) · [Contribute](https://github.com/isair/jarvis/pulls)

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

Jarvis is **free for personal use**. For commercial use, [get in touch](mailto:baris@writeme.com).

If it earns a place on your desktop, help keep it growing.

[**Sponsor on GitHub**](https://github.com/sponsors/isair) · [Buy a coffee](https://ko-fi.com/isair) · [Join the discussion](https://github.com/isair/jarvis/discussions)
