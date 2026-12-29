"""
⚙️ Jarvis Settings Window

Auto-generated settings UI driven by config metadata.
Reads/writes config.json directly and groups settings by category.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QWidget,
    QLabel, QLineEdit, QSpinBox, QDoubleSpinBox, QCheckBox,
    QComboBox, QScrollArea, QGroupBox, QFormLayout, QPushButton,
    QMessageBox, QSizePolicy, QListWidget, QListWidgetItem,
    QStackedWidget, QSplitter, QInputDialog, QFrame,
)
from PyQt6.QtCore import Qt, QSize, QTimer
from PyQt6.QtWidgets import QApplication
from PyQt6.QtGui import QFont

from jarvis.config import (
    get_default_config, load_config,
    get_config_path, _save_json, _load_json,
    SUPPORTED_CHAT_MODELS,
)
from jarvis.debug import debug_log
from jarvis.utils.audio_diagnostics import input_device_label
from desktop_app.themes import apply_theme, ThemeManager
try:
    from desktop_app.ai_core_widget import CORE_THEME_CHOICES
except Exception:
    CORE_THEME_CHOICES = [("classic_amber", "Classic Amber")]
from desktop_app.mcp_catalogue import CATALOGUE, CATALOGUE_BY_NAME, MCPEntry
from desktop_app.whisper_models import settings_model_choices


# ---------------------------------------------------------------------------
# Config field metadata
# ---------------------------------------------------------------------------

@dataclass
class FieldMeta:
    """Metadata for a single config field."""
    key: str
    label: str
    description: str
    category: str
    field_type: str  # "bool", "int", "float", "str", "choice", "device", "list"
    choices: Optional[List[tuple[str, str]]] = None  # [(value, display), ...]
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    step: Optional[float] = None
    suffix: Optional[str] = None
    nullable: bool = False  # Whether None/"" is a valid value (shows "Default" option)


# Categories and their display order
CATEGORIES = [
    ("llm", "🤖 LLM & AI Models"),
    ("llm_provider", "🔌 LLM Provider"),
    ("tts", "🔊 Text-to-Speech"),
    ("piper", "🎵 Piper TTS"),
    ("chatterbox", "🎭 Chatterbox TTS"),
    ("voice_input", "🎤 Voice Input"),
    ("wake", "👂 Wake Word"),
    ("voice_control", "🎙️ Voice Control"),
    ("whisper", "🗣️ Speech Recognition"),
    ("stt", "🎙️ Speech-to-Text Engine"),
    ("vad", "📊 Voice Activity Detection"),
    ("timing", "⏱️ Timing & Windows"),
    ("memory", "🧠 Memory & Dialogue"),
    ("location", "📍 Location"),
    ("features", "✨ Features"),
    ("ui", "🎨 Appearance"),
    ("mcps", "🔌 MCP Servers"),
    ("advanced", "🔧 Advanced"),
]


def _is_default_value(val: Any, default_val: Any) -> bool:
    """True when ``val`` should be treated as the default and omitted from
    ``config.json`` (the minimal-config invariant).

    A value equal to the default is omitted. An emptied nullable field reads
    back as ``None``; treat that as the default when the default is itself
    empty (``""`` or ``None``) so we never persist a ``null`` for a field
    that would just fall back anyway.
    """
    if val == default_val:
        return True
    return val is None and default_val in (None, "")


def _dictation_hotkey_choices() -> list:
    """Build platform-aware dictation hotkey dropdown choices."""
    from jarvis.dictation.dictation_engine import format_hotkey_display
    from jarvis.config import _default_dictation_hotkey
    default = _default_dictation_hotkey()
    options = [
        ("ctrl+alt", format_hotkey_display("ctrl+alt")),
        ("ctrl+cmd", format_hotkey_display("ctrl+cmd")),
        ("ctrl+shift+d", format_hotkey_display("ctrl+shift+d")),
        ("ctrl+shift", format_hotkey_display("ctrl+shift")),
    ]
    return [
        (val, f"{label} (default)" if val == default else label)
        for val, label in options
    ]


def _build_field_metadata() -> List[FieldMeta]:
    """Build the metadata registry for all user-facing config fields."""
    fields = []

    def f(key, label, desc, cat, ftype, **kw):
        fields.append(FieldMeta(key=key, label=label, description=desc,
                                category=cat, field_type=ftype, **kw))

    # --- LLM & AI Models ---
    # LM Studio is the only chat provider and qwen3-0.6b is
    # the only chat model. Intent/tool routing is deterministic; there is no
    # fast or judge model to configure.
    model_choices = [(mid, info["name"]) for mid, info in SUPPORTED_CHAT_MODELS.items()]
    f("llm_chat_model", "Chat Model", "The single LM Studio chat model",
      "llm", "choice", choices=model_choices)
    f("llm_base_url", "LM Studio URL",
      "LM Studio OpenAI-compatible server (default http://127.0.0.1:1234/v1)",
      "llm", "str")
    f("llm_chat_timeout_sec", "Chat Timeout", "Max seconds for chat responses",
      "llm", "float", min_val=10, max_val=600, step=10, suffix="s")
    f("llm_tools_timeout_sec", "Tools Timeout", "Max seconds for tool calls",
      "llm", "float", min_val=10, max_val=600, step=10, suffix="s")
    f("llm_embedding_timeout_sec", "Embedding Timeout",
      "Max seconds for optional embedding requests (embeddings are off by default)",
      "llm", "float", min_val=5, max_val=300, step=5, suffix="s")
    f("embeddings_enabled", "Embeddings (optional)",
      "Enable semantic memory/document embeddings. Disabled by default; "
      "memory search falls back to full-text search.",
      "llm", "bool")
    f("llm_thinking_enabled", "Chat Thinking Mode",
      "Let the chat model think/reason before answering (slower but may improve quality)",
      "llm", "bool")

    # --- LLM Provider ---
    # LM Studio is the only chat runtime. The model/URL fields live on the
    # LLM & AI Models page so there is a single source of truth.
    f("llm_provider", "Provider", "Local LLM runtime (LM Studio)",
      "llm_provider", "choice",
      choices=[("openai_compatible", "LM Studio (OpenAI-compatible)")])
    f("llm_api_key", "API Key",
      "Bearer token for LM Studio, if it requires one. Leave empty for none.",
      "llm_provider", "password", nullable=True)
    f("embedding_provider", "Embedding Provider",
      "Runtime for optional embeddings. Leave on 'Same as chat provider' "
      "unless your runtime has no embeddings endpoint.",
      "llm_provider", "choice",
      choices=[("", "Same as chat provider"),
               ("openai_compatible", "OpenAI-compatible server")])
    f("embedding_base_url", "Embedding Base URL",
      "Override base URL for optional embeddings. Leave empty to inherit "
      "from LM Studio.",
      "llm_provider", "str", nullable=True)
    f("embedding_api_key", "Embedding API Key",
      "Override bearer token for optional embeddings. Leave empty to inherit "
      "the LM Studio key.",
      "llm_provider", "password", nullable=True)
    f("embedding_model", "Embedding Model",
      "Optional embedding model name. Empty means embeddings are disabled.",
      "llm_provider", "str", nullable=True)

    # --- Text-to-Speech ---
    f("tts_enabled", "Enable TTS", "Enable text-to-speech output",
      "tts", "bool")
    f("tts_engine", "TTS Engine", "Speech synthesis engine",
      "tts", "choice",
      choices=[("home_assistant", "Home Assistant Pico (default)"),
               ("piper", "Piper (Neural, local)"),
               ("chatterbox", "Chatterbox (Voice Cloning, local)")])
    f("tts_rate", "Speech Rate", "Words per minute (200 = normal)",
      "tts", "int", min_val=80, max_val=400, step=10, suffix="WPM", nullable=True)
    f("tts_home_assistant_url", "Home Assistant URL",
      "Home Assistant base URL for Pico TTS synthesis",
      "tts", "str")
    f("tts_home_assistant_entity_id", "Pico TTS Entity",
      "Home Assistant TTS entity/engine ID",
      "tts", "str")
    f("tts_home_assistant_token_file", "Home Assistant Token File",
      "File containing the HA bearer token",
      "tts", "str", nullable=True)

    # --- Piper TTS ---
    f("tts_piper_length_scale", "Speed Scale",
      "Speech speed: <1.0 faster, >1.0 slower",
      "piper", "float", min_val=0.1, max_val=3.0, step=0.05)
    f("tts_piper_noise_scale", "Audio Variation",
      "Higher = more expressive",
      "piper", "float", min_val=0.0, max_val=2.0, step=0.05)
    f("tts_piper_noise_w", "Phoneme Width Variation",
      "Higher = more lively rhythm",
      "piper", "float", min_val=0.0, max_val=2.0, step=0.05)
    f("tts_piper_sentence_silence", "Sentence Silence",
      "Pause after each sentence",
      "piper", "float", min_val=0.0, max_val=2.0, step=0.05, suffix="s")
    f("tts_piper_model_path", "Custom Voice Model",
      "Path to .onnx voice model (leave empty for default)",
      "piper", "str", nullable=True)
    f("tts_piper_speaker", "Speaker ID",
      "Speaker index for multi-speaker models",
      "piper", "int", min_val=0, max_val=99, nullable=True)

    # --- Chatterbox TTS ---
    f("tts_chatterbox_device", "Device",
      "Compute device for Chatterbox",
      "chatterbox", "choice",
      choices=[("cuda", "CUDA (GPU)"), ("auto", "Auto"), ("cpu", "CPU")])
    f("tts_chatterbox_exaggeration", "Exaggeration",
      "Emotion exaggeration (0.0–1.0+)",
      "chatterbox", "float", min_val=0.0, max_val=2.0, step=0.05)
    f("tts_chatterbox_cfg_weight", "CFG Weight",
      "Quality/speed trade-off",
      "chatterbox", "float", min_val=0.0, max_val=2.0, step=0.05)
    f("tts_chatterbox_audio_prompt", "Voice Clone Audio",
      "Path to audio file for voice cloning (leave empty to disable)",
      "chatterbox", "str", nullable=True)

    # --- Voice Input ---
    f("voice_device", "Input Device",
      "Microphone device (name or index). Leave empty for system default.",
      "voice_input", "device")
    f("sample_rate", "Sample Rate",
      "Audio sample rate in Hz",
      "voice_input", "choice",
      choices=[("16000", "16000 Hz"), ("44100", "44100 Hz"), ("48000", "48000 Hz")])
    f("voice_min_energy", "Min Energy",
      "Minimum audio energy to register voice",
      "voice_input", "float", min_val=0.0, max_val=1.0, step=0.005)

    # --- Wake Word ---
    f("wake_word", "Wake Word",
      "Primary wake word to activate Jarvis",
      "wake", "str")
    f("wake_fuzzy_ratio", "Fuzzy Match Ratio",
      "How loosely to match the wake word (0.0–1.0)",
      "wake", "float", min_val=0.5, max_val=1.0, step=0.01)
    # --- Whisper ---
    f("whisper_model", "Model Size",
      "Whisper model size or local model reference",
      "whisper", "choice",
      choices=settings_model_choices())
    f("whisper_backend", "Backend",
      "Speech recognition backend",
      "whisper", "choice",
      choices=[("auto", "Auto"), ("mlx", "MLX (Apple Silicon)"),
               ("faster-whisper", "Faster Whisper")])
    f("whisper_device", "Compute Device",
      "Device for Whisper inference",
      "whisper", "choice",
      choices=[("auto", "Auto"), ("cuda", "CUDA (GPU)"), ("cpu", "CPU")])
    f("whisper_compute_type", "Compute Type",
      "Quantisation level for inference",
      "whisper", "choice",
      choices=[("int8", "INT8 (Fast)"), ("float16", "Float16"), ("float32", "Float32")])
    f("whisper_min_confidence", "Min Confidence",
      "Filter low-confidence segments (hallucination guard)",
      "whisper", "float", min_val=0.0, max_val=1.0, step=0.05)
    f("whisper_no_speech_threshold", "No-Speech Threshold",
      "Reject segments where no_speech_prob is at or above this value (filters hallucinations during silence)",
      "whisper", "float", min_val=0.0, max_val=1.0, step=0.05)

    # --- Speech-to-Text Engine ---
    f("stt_engine", "STT Engine",
      "Primary speech recognition engine",
      "stt", "choice",
      choices=[("vosk", "Home Assistant Vosk (Wyoming)"),
               ("whisper", "Whisper (local)"),
               ("auto", "Auto (Vosk)")])
    f("vosk_wyoming_host", "Vosk Wyoming Host",
      "Home Assistant / Wyoming Vosk host",
      "stt", "str")
    f("vosk_wyoming_port", "Vosk Wyoming Port",
      "Wyoming protocol port",
      "stt", "int", min_val=1, max_val=65535)
    f("vosk_ha_url", "Home Assistant URL",
      "Home Assistant base URL for STT REST fallback",
      "stt", "str")
    f("vosk_ha_entity", "HA STT Entity",
      "Home Assistant STT entity id (e.g. stt.vosk)",
      "stt", "str")
    f("vosk_language", "Vosk Language",
      "Recognition language for Vosk",
      "stt", "str")
    f("vosk_timeout_sec", "Vosk Timeout",
      "Seconds to wait for a Vosk transcript",
      "stt", "float", min_val=1, max_val=60, step=1, suffix="s")

    # --- Voice Control (metadata kept for category completeness; the custom
    # page below renders the interactive controls) ---
    f("voice_control_mode", "Voice Control Mode",
      "Choose between Wake Word and Push-to-Talk",
      "voice_control", "choice",
      choices=[("wake_word", "Wake Word"), ("push_to_talk", "Push-to-Talk")])
    f("push_to_talk_key", "Push-to-Talk Key",
      "Configured push-to-talk key name",
      "voice_control", "str")
    f("push_to_talk_enabled", "Push-to-Talk Enabled",
      "Enable push-to-talk mode",
      "voice_control", "bool")
    f("push_to_talk_global_capture", "Global Push-to-Talk",
      "Use a system-wide hotkey when supported (Wayland may fall back to focused capture)",
      "voice_control", "bool")
    f("push_to_talk_mode", "Global PTT Mode",
      "Hold-to-Talk (X11) or single-key Toggle (Wayland)",
      "voice_control", "choice",
      choices=[("auto", "Auto (Hold where supported, else Toggle)"),
               ("hold", "Hold-to-Talk"),
               ("toggle", "Single-Key Toggle")])

    # --- Appearance / Theme ---
    f("ui_theme", "Theme", "Application color theme",
      "ui", "choice",
      choices=[("dark_amber", "Dark Amber"), ("dark_graphite", "Dark Graphite"),
               ("dark_blue", "Dark Blue"), ("light", "Light")])
    f("ui_accent_color", "Accent Color", "Hex accent color (e.g. #f59e0b)",
      "ui", "str")
    f("ui_core_theme", "Energy Core", "Selectable Jarvis energy core theme",
      "ui", "choice",
      choices=list(CORE_THEME_CHOICES))
    f("jarvis_display_mode", "Jarvis Display Mode",
      "How the reactor HUD is shown during a turn",
      "ui", "choice",
      choices=[("always_large", "Always Large Jarvis"),
               ("small_while_thinking", "Small Only While Thinking"),
               ("always_small", "Always Small Jarvis")])
    for _alias in ("display_mode", "hud_display_mode"):
        f(_alias, "Jarvis Display Mode",
          "How the reactor HUD is shown during a turn",
          "ui", "choice",
          choices=[("always_large", "Always Large Jarvis"),
                   ("small_while_thinking", "Small Only While Thinking"),
                   ("always_small", "Always Small Jarvis")])
    f("small_jarvis_position", "Small Jarvis Position",
      "Corner used for the small reactor",
      "ui", "choice",
      choices=[("bottom_left", "Bottom Left"),
               ("bottom_right", "Bottom Right")])
    for _alias in ("small_position", "small_jarvis_corner"):
        f(_alias, "Small Jarvis Position",
          "Corner used for the small reactor",
          "ui", "choice",
          choices=[("bottom_left", "Bottom Left"),
                   ("bottom_right", "Bottom Right")])
    for _alias in ("core_theme", "ai_core_theme", "core_style", "energy_core", "reactor_theme", "ai_core_style",
                   "ui_core", "ui_core_style", "ui_energy_core", "core", "style"):
        f(_alias, "Energy Core", "Selectable Jarvis energy core theme",
          "ui", "choice",
          choices=list(CORE_THEME_CHOICES))

    # --- VAD ---
    f("vad_enabled", "Enable VAD",
      "Use Voice Activity Detection",
      "vad", "bool")
    f("vad_aggressiveness", "Aggressiveness",
      "VAD aggressiveness (0=least, 3=most aggressive)",
      "vad", "int", min_val=0, max_val=3)
    f("endpoint_silence_ms", "Endpoint Silence",
      "Silence duration to end an utterance",
      "vad", "int", min_val=100, max_val=5000, step=50, suffix="ms")
    f("max_utterance_ms", "Max Utterance",
      "Maximum single utterance duration",
      "vad", "int", min_val=1000, max_val=60000, step=1000, suffix="ms")
    f("tts_max_utterance_ms", "Max Utterance (During TTS)",
      "Shorter timeout during TTS for quick stop detection",
      "vad", "int", min_val=500, max_val=10000, step=500, suffix="ms")

    # --- Timing & Windows ---
    f("voice_collect_seconds", "Collect Window",
      "Time to collect speech after wake word",
      "timing", "float", min_val=1.0, max_val=30.0, step=0.5, suffix="s")
    f("voice_max_collect_seconds", "Max Collect Window",
      "Maximum time to collect continuous speech",
      "timing", "float", min_val=10.0, max_val=600.0, step=10, suffix="s")
    f("hot_window_enabled", "Hot Window",
      "Enable follow-up window after responses",
      "timing", "bool")
    f("hot_window_seconds", "Hot Window Duration",
      "Duration of follow-up window",
      "timing", "float", min_val=1.0, max_val=30.0, step=0.5, suffix="s")
    f("transcript_buffer_duration_sec", "Transcript Buffer",
      "Duration of rolling transcript history for intent judging",
      "timing", "float", min_val=10, max_val=600, step=10, suffix="s")

    # --- Memory & Dialogue ---
    f("dialogue_memory_timeout", "Memory & Diary Window",
      "Duration for dialogue memory and forced diary updates",
      "memory", "float", min_val=30, max_val=3600, step=30, suffix="s")
    f("memory_enrichment_max_results", "Enrichment Results",
      "Max memory results for context enrichment",
      "memory", "int", min_val=1, max_val=50)
    f("memory_enrichment_source", "Enrichment Source",
      "Which memory system enriches replies: all (diary + graph), diary only, or graph only",
      "memory", "choice", choices=[("diary", "Diary only"), ("graph", "Graph only"), ("all", "All (diary + graph)")])
    f("tool_carryover_max_turns", "Tool Carryover Turns",
      "How many prior replies' tool results to keep visible for follow-up questions",
      "memory", "int", min_val=0, max_val=10)
    f("tool_carryover_per_entry_chars", "Tool Carryover Length",
      "Chars kept per carried-over tool result (UNTRUSTED fence markers preserved)",
      "memory", "int", min_val=200, max_val=8000, step=100)
    f("agentic_max_turns", "Agentic Max Turns",
      "Maximum turns in agentic tool-use loops",
      "memory", "int", min_val=1, max_val=30)

    # --- Location ---
    f("location_enabled", "Enable Location",
      "Allow location-aware responses",
      "location", "bool")
    f("location_auto_detect", "Auto-Detect",
      "Automatically detect location from IP",
      "location", "bool")
    f("location_cache_minutes", "Cache Duration",
      "Minutes to cache location data",
      "location", "int", min_val=1, max_val=1440, step=5, suffix="min")
    f("location_ip_address", "IP Address Override",
      "Manual IP for geolocation (leave empty for auto)",
      "location", "str", nullable=True)
    f("location_cgnat_resolve_public_ip", "CGNAT Resolve",
      "Resolve public IP when behind CGNAT",
      "location", "bool")

    # --- Features ---
    f("background_tasks_enabled", "Background Tasks",
      "Enable background work and the Task Centre. Uses extra system resources. "
      "Restart Jarvis to apply changes to background execution.",
      "features", "bool")
    f("web_search_enabled", "Web Search",
      "Enable web search tool",
      "features", "bool")
    f("brave_search_api_key", "Brave Search API Key",
      "Optional. When set, Brave is used as the primary fallback if DuckDuckGo "
      "is blocked. Free tier: 2,000 queries/month at api.search.brave.com.",
      "features", "str", nullable=True)
    f("wikipedia_fallback_enabled", "Wikipedia Fallback",
      "Use Wikipedia as a last-resort source when other search engines fail. "
      "No key, no account, privacy-light.",
      "features", "bool")
    f("document_search_enabled", "Local Document Search",
      "Search the text and Markdown folders you choose",
      "features", "bool")
    f("skills_enabled", "Local Skills",
      "Use instructions from local SKILL.md packages in the folders you choose",
      "features", "bool")
    f("skills_paths", "Skill Library Folders",
      "Folders containing skill directories. Only add instructions you trust. Scripts are not run automatically.",
      "features", "list")
    f("document_search_paths", "Document Search Folders",
      "Folders Jarvis may read for document search (.txt and .md files only)",
      "features", "list")
    f("low_power_mode", "Low Power Mode",
      "Reduce background LLM residency and skip LLM startup warmup",
      "features", "bool")
    f("tune_enabled", "Startup Tune",
      "Play startup sound",
      "features", "bool")
    f("dictation_enabled", "Dictation Mode",
      "Hold a hotkey to record speech, release to paste transcription into any app",
      "features", "bool")
    f("dictation_hotkey", "Dictation Hotkey",
      "Key combination to hold for dictation. Double-tap for hands-free mode.",
      "features", "choice", choices=_dictation_hotkey_choices())
    f("dictation_filler_removal", "Filler Word Removal",
      "Use the local LLM to remove filler words (um, uh, like) from dictation output",
      "features", "bool")
    f("dictation_thinking_enabled", "Dictation Thinking Mode",
      "Let the LLM think when cleaning dictation (adds latency after each dictation)",
      "features", "bool")
    f("dictation_custom_dictionary", "Custom Dictionary",
      "Correction rules for dictation. Use 'wrong -> right' format (e.g. 'Jarvice -> Jarvis')",
      "features", "list")

    # --- Home Assistant ---
    f("home_assistant_url", "Home Assistant URL",
      "Base URL for local tool actions such as light control",
      "advanced", "str")
    f("home_assistant_light_entity", "Default Light Entity",
      "Entity ID used when a voice command does not name a light",
      "advanced", "str")
    f("home_assistant_token_file", "Home Assistant Token File",
      "File containing the HA bearer token for local tool actions",
      "advanced", "str", nullable=True)

    # --- Advanced ---
    f("echo_energy_threshold", "Echo Energy Threshold",
      "Threshold for echo detection",
      "advanced", "float", min_val=0.0, max_val=10.0, step=0.1)
    f("echo_tolerance", "Echo Tolerance",
      "Time tolerance for echo detection",
      "advanced", "float", min_val=0.0, max_val=2.0, step=0.05, suffix="s")

    # --- OpenRGB Peripheral Lighting ---
    f("rgb_enabled", "OpenRGB Integration",
      "Drive keyboard/mouse RGB lighting with Jarvis core color and effects",
      "features", "bool")
    f("rgb_host", "OpenRGB Host",
      "OpenRGB SDK server host (default 127.0.0.1)",
      "features", "str")
    f("rgb_port", "OpenRGB Port",
      "OpenRGB SDK port (default 6742)",
      "features", "int", min_val=1, max_val=65535, step=1)
    f("rgb_brightness", "Global Brightness",
      "Global LED brightness 0-100",
      "features", "int", min_val=0, max_val=100, step=1)
    f("rgb_animation_speed", "Animation Speed",
      "Animation speed multiplier (0.5 slow - 2.0 fast)",
      "features", "float", min_val=0.1, max_val=3.0, step=0.1)
    f("rgb_audio_reaction", "Audio Reaction",
      "Make LEDs react to TTS audio amplitude during SPEAKING",
      "features", "bool")
    f("rgb_test_mode", "Test Mode",
      "Run a 2-second test effect when enabled",
      "features", "bool")
    f("rgb_status", "OpenRGB Status",
      "Live connection, device and error status",
      "features", "status")

    return fields


FIELD_METADATA = _build_field_metadata()


# ---------------------------------------------------------------------------
# Audio device enumeration
# ---------------------------------------------------------------------------

def get_input_devices() -> List[tuple[str, str]]:
    """Return list of (value, display_name) for available audio input devices.

    Returns [("", "System Default")] if sounddevice is not available.
    """
    devices: List[tuple[str, str]] = [("", "🔧 System Default")]
    try:
        import sounddevice as sd
        for idx, dev in enumerate(sd.query_devices()):
            try:
                max_in = int(dev.get("max_input_channels", 0))
            except Exception:
                max_in = 0
            if max_in > 0:
                devices.append((str(idx), f"🎤 {input_device_label(sd, dev)}"))
    except Exception as e:
        debug_log(f"could not enumerate audio devices: {e}", "settings")
    return devices


# ---------------------------------------------------------------------------
# Widget builders
# ---------------------------------------------------------------------------

class SettingsWindow(QDialog):
    """Auto-generated settings UI driven by config field metadata."""

    def __init__(self, parent=None, rgb_actions: Optional[dict] = None,
             ptt_controller=None):
        super().__init__(parent)
        self.setWindowTitle("⚙️ Jarvis Settings")
        self.setMinimumSize(780, 560)
        self.resize(840, 620)
        self._widgets: Dict[str, Any] = {}  # key -> widget
        self._rgb_actions = rgb_actions or {}  # key -> widget
        self._ptt_controller = ptt_controller
        self._config_path = get_config_path()
        self._current_config = _load_json(self._config_path)
        self._defaults = get_default_config()
        self._merged = {**self._defaults, **self._current_config}

        apply_theme(self, self._merged.get("ui_theme", "dark_amber"),
                    self._merged.get("ui_accent_color"))
        self._build_ui()

    # -- UI construction ----------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # Header
        header = QLabel("⚙️ Settings")
        header.setObjectName("title")
        layout.addWidget(header)

        subtitle = QLabel("Changes are saved to config.json. Restart Jarvis to apply.")
        subtitle.setObjectName("subtitle")
        layout.addWidget(subtitle)

        # Sidebar + content area
        content_layout = QHBoxLayout()
        content_layout.setSpacing(12)

        # Category sidebar
        self._sidebar = QListWidget()
        self._sidebar.setFixedWidth(200)
        self._sidebar.setIconSize(QSize(0, 0))
        content_layout.addWidget(self._sidebar)

        # Stacked content pages
        self._pages = QStackedWidget()
        content_layout.addWidget(self._pages, 1)

        # Build pages from categories
        fields_by_cat: Dict[str, List[FieldMeta]] = {}
        for fm in FIELD_METADATA:
            fields_by_cat.setdefault(fm.category, []).append(fm)

        for cat_key, cat_label in CATEGORIES:
            if cat_key == "mcps":
                page = self._build_mcp_page()
            elif cat_key == "voice_control":
                page = self._build_voice_control_page()
            else:
                cat_fields = fields_by_cat.get(cat_key, [])
                if not cat_fields:
                    continue
                page = self._build_category_tab(cat_fields)
            self._pages.addWidget(page)

            item = QListWidgetItem(cat_label)
            item.setSizeHint(QSize(0, 40))
            self._sidebar.addItem(item)

        self._sidebar.currentRowChanged.connect(self._pages.setCurrentIndex)
        self._sidebar.setCurrentRow(0)

        layout.addLayout(content_layout, 1)

        # Button row
        btn_layout = QHBoxLayout()
        btn_layout.setContentsMargins(0, 0, 0, 0)

        reset_btn = QPushButton("↩️ Reset to Defaults")
        reset_btn.setObjectName("danger")
        reset_btn.clicked.connect(self._on_reset)
        btn_layout.addWidget(reset_btn)

        btn_layout.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)

        save_btn = QPushButton("💾 Save")
        save_btn.setObjectName("primary")
        save_btn.clicked.connect(self._on_save)
        btn_layout.addWidget(save_btn)

        layout.addLayout(btn_layout)

    def _build_category_tab(self, fields: List[FieldMeta]) -> QWidget:
        """Build a scrollable form for a category's fields."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        container = QWidget()
        form = QFormLayout(container)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(14)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        for fm in fields:
            widget = self._create_widget(fm)
            self._widgets[fm.key] = widget

            # Label with tooltip
            label = QLabel(fm.label)
            label.setToolTip(fm.description)
            label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

            form.addRow(label, widget)

        # Spacer at bottom
        form.addRow(QLabel(""), QLabel(""))

        scroll.setWidget(container)
        return scroll

    def _create_widget(self, fm: FieldMeta) -> QWidget:
        """Create the appropriate input widget for a field."""
        current = self._merged.get(fm.key)

        if fm.field_type == "bool":
            w = QCheckBox()
            w.setChecked(bool(current))
            w.setToolTip(fm.description)
            return w

        if fm.field_type == "int":
            if fm.nullable:
                return self._create_nullable_int(fm, current)
            w = QSpinBox()
            w.setMinimum(int(fm.min_val) if fm.min_val is not None else -999999)
            w.setMaximum(int(fm.max_val) if fm.max_val is not None else 999999)
            w.setSingleStep(int(fm.step) if fm.step else 1)
            if fm.suffix:
                w.setSuffix(f" {fm.suffix}")
            try:
                w.setValue(int(current) if current is not None else 0)
            except (TypeError, ValueError):
                w.setValue(0)
            w.setToolTip(fm.description)
            return w

        if fm.field_type == "float":
            w = QDoubleSpinBox()
            w.setDecimals(3)
            w.setMinimum(fm.min_val if fm.min_val is not None else -999999.0)
            w.setMaximum(fm.max_val if fm.max_val is not None else 999999.0)
            w.setSingleStep(fm.step if fm.step else 0.1)
            if fm.suffix:
                w.setSuffix(f" {fm.suffix}")
            try:
                w.setValue(float(current) if current is not None else 0.0)
            except (TypeError, ValueError):
                w.setValue(0.0)
            w.setToolTip(fm.description)
            return w

        if fm.field_type in ("choice", "device"):
            w = QComboBox()
            choices = get_input_devices() if fm.field_type == "device" else (fm.choices or [])
            for val, display in choices:
                w.addItem(display, val)
            cur_str = str(current) if current is not None else ""
            idx = w.findData(cur_str)
            if idx < 0:
                w.addItem(cur_str, cur_str)
                idx = w.count() - 1
                debug_log(f"preserving unlisted selection for {fm.key}", "settings")
            w.setCurrentIndex(idx)
            w.setToolTip(fm.description)
            return w

        if fm.field_type == "list":
            return self._create_list_widget(fm, current)

        if fm.field_type == "password":
            w = QLineEdit()
            w.setEchoMode(QLineEdit.EchoMode.Password)
            w.setText(str(current) if current not in (None, "") else "")
            if fm.nullable:
                w.setPlaceholderText("Leave empty for none")
            w.setToolTip(fm.description)
            return w

        if fm.field_type == "status":
            container = QWidget()
            layout = QVBoxLayout(container)
            layout.setContentsMargins(0, 0, 0, 0)
            label = QLabel("Loading status …")
            label.setWordWrap(True)
            layout.addWidget(label)

            actions = self._rgb_actions or {}
            if actions.get("test_color") or actions.get("reconnect"):
                row = QHBoxLayout()
                if actions.get("test_color"):
                    combo = QComboBox()
                    for text, hex_color in (
                        ("Orange", "#ffa500"),
                        ("Rot", "#ff0000"),
                        ("Cyan", "#00ffff"),
                        ("Blau", "#0000ff"),
                    ):
                        combo.addItem(text, hex_color)
                    btn = QPushButton("Test Color")
                    btn.clicked.connect(
                        lambda: actions["test_color"](combo.currentData())
                    )
                    row.addWidget(combo)
                    row.addWidget(btn)
                if actions.get("reconnect"):
                    btn = QPushButton("Reconnect")
                    btn.clicked.connect(actions["reconnect"])
                    row.addWidget(btn)
                layout.addLayout(row)

            def _refresh_status() -> None:
                from jarvis.rgb.status import format_status, read_status

                label.setText(format_status(read_status()))

            timer = QTimer(container)
            timer.timeout.connect(_refresh_status)
            timer.start(2000)
            _refresh_status()
            return container

        # Default: string field
        w = QLineEdit()
        w.setText(str(current) if current not in (None, "") else "")
        if fm.nullable:
            w.setPlaceholderText("Leave empty for default")
        w.setToolTip(fm.description)
        return w

    def _create_nullable_int(self, fm: FieldMeta, current: Any) -> QWidget:
        """Create a combo + spinbox for an int field that can be None."""
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        check = QCheckBox("Custom")
        spin = QSpinBox()
        spin.setMinimum(int(fm.min_val) if fm.min_val is not None else 0)
        spin.setMaximum(int(fm.max_val) if fm.max_val is not None else 999999)
        spin.setSingleStep(int(fm.step) if fm.step else 1)
        if fm.suffix:
            spin.setSuffix(f" {fm.suffix}")

        has_value = current is not None
        check.setChecked(has_value)
        spin.setEnabled(has_value)
        try:
            spin.setValue(int(current) if has_value else 0)
        except (TypeError, ValueError):
            spin.setValue(0)

        check.toggled.connect(spin.setEnabled)

        layout.addWidget(check)
        layout.addWidget(spin, 1)

        # Store both widgets for value extraction
        container._check = check  # type: ignore[attr-defined]
        container._spin = spin  # type: ignore[attr-defined]
        container.setToolTip(fm.description)
        return container

    def _create_list_widget(self, fm: FieldMeta, current: Any) -> QWidget:
        """Create a list editor with add/remove buttons."""
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        list_w = QListWidget()
        list_w.setMinimumHeight(100)
        list_w.setMaximumHeight(160)
        list_w.setToolTip(fm.description)

        # Populate with current values
        if isinstance(current, list):
            for item in current:
                if isinstance(item, str) and item.strip():
                    list_w.addItem(item.strip())

        layout.addWidget(list_w)

        btn_layout = QHBoxLayout()
        btn_layout.setContentsMargins(0, 0, 0, 0)
        btn_layout.setSpacing(6)

        add_btn = QPushButton("+ Add")
        edit_btn = QPushButton("✏️ Edit")
        remove_btn = QPushButton("− Remove")
        btn_layout.addWidget(add_btn)
        btn_layout.addWidget(edit_btn)
        btn_layout.addWidget(remove_btn)
        btn_layout.addStretch()

        layout.addLayout(btn_layout)

        def _on_add():
            text, ok = QInputDialog.getText(
                self, f"Add {fm.label}",
                "Enter value (e.g. 'wrong -> right'):",
            )
            if ok and text.strip():
                list_w.addItem(text.strip())

        def _on_edit():
            item = list_w.currentItem()
            if item is None:
                return
            text, ok = QInputDialog.getText(
                self, f"Edit {fm.label}",
                "Edit value:",
                text=item.text(),
            )
            if ok and text.strip():
                item.setText(text.strip())

        def _on_remove():
            row = list_w.currentRow()
            if row >= 0:
                list_w.takeItem(row)

        add_btn.clicked.connect(_on_add)
        edit_btn.clicked.connect(_on_edit)
        remove_btn.clicked.connect(_on_remove)

        # Store the list widget for value extraction
        container._list_widget = list_w  # type: ignore[attr-defined]
        return container

    # -- Voice control page --------------------------------------------------

    def _build_voice_control_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        container = QWidget()
        form = QFormLayout(container)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(12)

        self._voice_widgets: Dict[str, Any] = {}

        mode_combo = QComboBox()
        mode_combo.addItem("Wake Word", "wake_word")
        mode_combo.addItem("Push-to-Talk", "push_to_talk")
        mode_combo.setCurrentIndex(0 if self._merged.get("voice_control_mode", "wake_word") == "wake_word" else 1)
        mode_combo.setToolTip("Wake Word keeps listening for the wake phrase. Push-to-Talk records only while a key is held.")
        self._voice_widgets["mode"] = mode_combo
        form.addRow("Speech Mode", mode_combo)

        key_label = QLabel("—")
        key_label.setStyleSheet("font-weight: 600;")
        self._voice_widgets["key_label"] = key_label
        form.addRow("Push-to-Talk Key", key_label)

        key_btn = QPushButton("Set Push-to-Talk Key")
        key_btn.clicked.connect(self._capture_push_to_talk_key)
        self._voice_widgets["key_button"] = key_btn
        form.addRow("Key Binding", key_btn)

        reset_key_btn = QPushButton("Reset Key")
        reset_key_btn.clicked.connect(self._reset_push_to_talk_key)
        self._voice_widgets["reset_key_button"] = reset_key_btn
        form.addRow("", reset_key_btn)

        key_warning = QLabel("")
        key_warning.setWordWrap(True)
        key_warning.setStyleSheet("color: #f59e0b; font-size: 11px;")
        key_warning.setVisible(False)
        self._voice_widgets["key_warning"] = key_warning
        form.addRow("", key_warning)
        self._refresh_voice_key()

        self._ptt_group = QWidget()
        ptt_layout = QVBoxLayout(self._ptt_group)
        ptt_layout.setContentsMargins(0, 0, 0, 0)
        ptt_layout.setSpacing(8)

        ptt_layout.addWidget(QLabel("Global PTT Mode"))
        ptt_mode_combo = QComboBox()
        ptt_mode_combo.addItem("Auto (hold preferred, toggle fallback)", "auto")
        ptt_mode_combo.addItem("Hold-to-Talk", "hold")
        ptt_mode_combo.addItem("Single-Key Toggle", "toggle")
        _mode_index = ptt_mode_combo.findData(
            str(self._merged.get("push_to_talk_mode", "auto") or "auto")
        )
        if _mode_index >= 0:
            ptt_mode_combo.setCurrentIndex(_mode_index)
        ptt_mode_combo.setToolTip(
            "Hold-to-Talk uses the native KGlobalAccel helper on KDE Wayland. "
            "Single-Key Toggle uses the same helper (press again to stop); "
            "the XDG portal is a last-resort fallback. Auto prefers hold "
            "and falls back to toggle. Changes apply when Jarvis restarts."
        )
        self._voice_widgets["ptt_mode"] = ptt_mode_combo
        ptt_layout.addWidget(ptt_mode_combo)

        global_capture = QCheckBox("Global key capture (X11 / supported Wayland)")
        global_capture.setChecked(bool(self._merged.get("push_to_talk_global_capture", True)))
        global_capture.setToolTip(
            "Disable this on Wayland sessions where global keyboard hooks are "
            "restricted; Push-to-Talk then works while Jarvis is focused."
        )
        self._voice_widgets["global_capture"] = global_capture
        ptt_layout.addWidget(global_capture)

        global_status = QLabel("Global capture: checking...")
        global_status.setWordWrap(True)
        global_status.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self._voice_widgets["global_status"] = global_status
        self._update_global_status()
        ptt_layout.addWidget(global_status)

        whisper_label = QLabel("Whisper: checking...")
        whisper_label.setWordWrap(True)
        self._voice_widgets["whisper_label"] = whisper_label
        ptt_layout.addWidget(whisper_label)

        mic_label = QLabel("Microphone: checking...")
        mic_label.setWordWrap(True)
        self._voice_widgets["mic_label"] = mic_label
        ptt_layout.addWidget(mic_label)

        test_row = QHBoxLayout()
        test_act = QPushButton("Test Activation Sound")
        test_act.clicked.connect(lambda: self._test_ptt_sound("ptt_activate"))
        test_row.addWidget(test_act)
        test_deact = QPushButton("Test Deactivation Sound")
        test_deact.clicked.connect(lambda: self._test_ptt_sound("ptt_deactivate"))
        test_row.addWidget(test_deact)
        ptt_layout.addLayout(test_row)

        note = QLabel(
            "Global key capture needs X11 or a session that exposes a global keyboard "
            "API. On Wayland, if global capture is unavailable, Jarvis will use the "
            "supported fallback: hold the key while Jarvis is focused."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #94a3b8; font-size: 11px;")
        ptt_layout.addWidget(note)

        form.addRow("Push-to-Talk", self._ptt_group)

        self._update_voice_status()
        mode_combo.currentIndexChanged.connect(self._on_voice_mode_changed)
        self._refresh_voice_key()
        self._on_voice_mode_changed()

        scroll.setWidget(container)
        return scroll

    def _on_voice_mode_changed(self) -> None:
        ptt_mode = self._voice_widgets["mode"].currentData() == "push_to_talk"
        self._ptt_group.setVisible(ptt_mode)
        self._voice_widgets["key_button"].setVisible(ptt_mode)
        self._voice_widgets["reset_key_button"].setVisible(ptt_mode)

    def _refresh_voice_key(self) -> None:
        key = str(self._merged.get("push_to_talk_key", "Key.ctrl"))
        try:
            from desktop_app.key_names import format_pynput_key, is_valid_canonical_key
            valid = is_valid_canonical_key(key)
            text = format_pynput_key(key)
        except Exception:
            valid = True
            text = key
        label = self._voice_widgets.get("key_label")
        if label is not None:
            if valid:
                label.setText(text)
                label.setStyleSheet("font-weight: 600;")
                label.setToolTip("")
            else:
                label.setText(f"{text} (invalid)")
                label.setStyleSheet("color: #f59e0b; font-weight: 600;")
                label.setToolTip(
                    "Invalid PTT key. Choose a valid key (e.g. F9) with "
                    "'Set Push-to-Talk Key'."
                )
        warning = self._voice_widgets.get("key_warning")
        if warning is not None:
            if valid:
                warning.setText("")
                warning.setVisible(False)
            else:
                warning.setText(
                    f"Invalid PTT key {key!r}. The global helper will not register "
                    "it. Choose a valid key (e.g. F9) with 'Set Push-to-Talk Key'."
                )
                warning.setVisible(True)

    def _capture_push_to_talk_key(self) -> None:
        """Capture the next key using Qt focus events.

        This works on Wayland where global pynput hooks are unavailable and
        does not depend on a background listener thread. Escape cancels.
        """
        if getattr(self, "_key_capture_active", False):
            return
        from desktop_app.key_names import qt_key_to_canonical, format_key

        button = self._voice_widgets["key_button"]
        old_text = button.text()
        self._key_capture_active = True
        self._key_capture_button = button
        self._key_capture_old_text = old_text
        button.setText("Press any key... (Esc cancel)")
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

        def finish(canonical: str | None = None, cancelled: bool = False) -> None:
            if not getattr(self, "_key_capture_active", False):
                return
            self._key_capture_active = False
            if app is not None:
                try:
                    app.removeEventFilter(self)
                except Exception:
                    pass
            button.setText(old_text)
            if cancelled:
                QMessageBox.information(
                    self, "Push-to-Talk Key",
                    "Key selection cancelled. The previous key was kept.",
                )
                return
            if canonical:
                self._merged["push_to_talk_key"] = canonical
                self._refresh_voice_key()
                self._voice_widgets["key_label"].setText(format_key(canonical))

        self._key_capture_finish = finish
        QTimer.singleShot(15000, lambda: finish(None, cancelled=True))

    def eventFilter(self, obj, event) -> bool:
        if getattr(self, "_key_capture_active", False):
            from PyQt6.QtCore import QEvent
            from desktop_app.key_names import qt_key_to_canonical, format_key
            if event.type() == QEvent.Type.KeyPress:
                if getattr(event, "isAutoRepeat", lambda: False)():
                    return True
                if event.key() == Qt.Key.Key_Escape:
                    if getattr(self, "_key_capture_finish", None):
                        self._key_capture_finish(cancelled=True)
                    return True
                canonical = qt_key_to_canonical(event.key(), event.text())
                if canonical:
                    if getattr(self, "_key_capture_finish", None):
                        self._key_capture_finish(canonical)
                    return True
            return True
        return super().eventFilter(obj, event)

    def _reset_push_to_talk_key(self) -> None:
        from desktop_app.push_to_talk import format_pynput_key
        self._merged["push_to_talk_key"] = "Key.ctrl"
        self._refresh_voice_key()
        self._voice_widgets["key_label"].setText("Ctrl")

    def _test_ptt_sound(self, name: str) -> None:
        try:
            from desktop_app.sounds import SoundPlayer
            player = SoundPlayer()
            if not player.play(name):
                QMessageBox.warning(
                    self, "Sound",
                    f"Could not play {name}: {player.last_error or 'unknown audio error'}",
                )
        except Exception as exc:
            QMessageBox.warning(self, "Sound", f"Could not play sound: {exc}")

    def _update_global_status(self) -> None:
        label = self._voice_widgets.get("global_status")
        if label is None:
            return
        controller = getattr(self, "_ptt_controller", None)
        if controller is not None:
            text = controller.global_hotkey_status_text()
        else:
            try:
                from PyQt6.QtGui import QGuiApplication
                plat = QGuiApplication.platformName().lower()
            except Exception:
                plat = ""
            if not bool(self._merged.get("push_to_talk_global_capture", True)):
                text = "Global capture: disabled (focused capture only)"
            else:
                mode = str(self._merged.get("push_to_talk_mode", "auto") or "auto")
                mode_labels = {
                    "auto": "Auto (hold preferred, toggle fallback)",
                    "hold": "Hold-to-Talk",
                    "toggle": "Single-Key Toggle",
                }
                if "wayland" in plat:
                    text = (f"Global PTT mode: {mode_labels.get(mode, mode)}. "
                            "Registration is checked when Jarvis starts; "
                            "hold-to-talk needs the native KGlobalAccel helper.")
                else:
                    text = (f"Global PTT mode: {mode_labels.get(mode, mode)}. "
                            "X11 uses a global key listener.")
        label.setText(str(text))
        lowered = str(text).lower()
        if "failed" in lowered or "lost" in lowered or "not started" in lowered:
            label.setStyleSheet("color: #f59e0b; font-size: 11px;")
        elif "disabled" in lowered or "stopped" in lowered:
            label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        else:
            label.setStyleSheet("color: #22c55e; font-size: 11px;")

    def on_global_hotkey_status(self, status: str) -> None:
        label = self._voice_widgets.get("global_status")
        if label is None:
            return
        label.setText(str(status))
        lowered = str(status).lower()
        if "failed" in lowered or "lost" in lowered or "not started" in lowered:
            label.setStyleSheet("color: #f59e0b; font-size: 11px;")
        elif "disabled" in lowered or "stopped" in lowered:
            label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        else:
            label.setStyleSheet("color: #22c55e; font-size: 11px;")

    def _update_voice_status(self) -> None:
        whisper_label = self._voice_widgets.get("whisper_label")
        mic_label = self._voice_widgets.get("mic_label")
        if whisper_label is None:
            return
        try:
            from jarvis.listening.listener import FASTER_WHISPER_AVAILABLE
            if FASTER_WHISPER_AVAILABLE:
                whisper_label.setText("Whisper: available (faster-whisper)")
                whisper_label.setStyleSheet("color: #22c55e;")
            else:
                whisper_label.setText("Whisper: not available. Install faster-whisper / required model support.")
                whisper_label.setStyleSheet("color: #ef4444;")
        except Exception as exc:
            whisper_label.setText(f"Whisper: unavailable ({exc})")
            whisper_label.setStyleSheet("color: #ef4444;")
        try:
            import sounddevice as sd
            inputs = [d for d in sd.query_devices() if d.get("max_input_channels", 0) > 0]
            if inputs:
                mic_label.setText(f"Microphone: available ({len(inputs)} input device(s))")
                mic_label.setStyleSheet("color: #22c55e;")
            else:
                mic_label.setText("Microphone: no input device found.")
                mic_label.setStyleSheet("color: #ef4444;")
        except Exception as exc:
            mic_label.setText(f"Microphone: unavailable ({exc})")
            mic_label.setStyleSheet("color: #ef4444;")

    def _get_voice_values(self) -> Dict[str, Any]:
        return {
            "voice_control_mode": self._voice_widgets["mode"].currentData(),
            "push_to_talk_key": str(self._merged.get("push_to_talk_key", "Key.ctrl")),
            "push_to_talk_global_capture": bool(
                self._voice_widgets["global_capture"].isChecked()
            ),
            "push_to_talk_mode": str(
                self._voice_widgets["ptt_mode"].currentData() or "auto"
            ),
        }

    def _apply_voice_values(self, values: Dict[str, Any]) -> None:
        if "voice_control_mode" in values:
            idx = self._voice_widgets["mode"].findData(values["voice_control_mode"])
            if idx >= 0:
                self._voice_widgets["mode"].setCurrentIndex(idx)
        if "push_to_talk_key" in values:
            self._merged["push_to_talk_key"] = str(values["push_to_talk_key"])
            self._refresh_voice_key()
        if "push_to_talk_mode" in values:
            combo = self._voice_widgets.get("ptt_mode")
            if combo is not None:
                idx = combo.findData(str(values["push_to_talk_mode"]))
                if idx >= 0:
                    combo.setCurrentIndex(idx)

    # -- MCP management page ------------------------------------------------

    def _build_mcp_page(self) -> QWidget:
        """Build the MCP servers management page."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # Header
        desc = QLabel(
            "MCP (Model Context Protocol) servers give Jarvis extra tools — "
            "file access, web search, databases, and more."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #a1a1aa; font-size: 13px;")
        layout.addWidget(desc)

        # Server list
        self._mcp_list = QListWidget()
        self._mcp_list.setMinimumHeight(180)
        self._mcp_list.setMaximumHeight(300)
        layout.addWidget(self._mcp_list)

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.setContentsMargins(0, 0, 0, 0)
        btn_layout.setSpacing(6)

        add_catalogue_btn = QPushButton("📦 Add from Catalogue")
        add_catalogue_btn.setToolTip("Pick from a list of popular MCP servers")
        add_catalogue_btn.clicked.connect(self._on_mcp_add_catalogue)
        btn_layout.addWidget(add_catalogue_btn)

        add_custom_btn = QPushButton("+ Add Custom")
        add_custom_btn.setToolTip("Manually configure an MCP server")
        add_custom_btn.clicked.connect(self._on_mcp_add_custom)
        btn_layout.addWidget(add_custom_btn)

        edit_btn = QPushButton("✏️ Edit")
        edit_btn.clicked.connect(self._on_mcp_edit)
        btn_layout.addWidget(edit_btn)

        remove_btn = QPushButton("− Remove")
        remove_btn.clicked.connect(self._on_mcp_remove)
        btn_layout.addWidget(remove_btn)

        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        # Details panel for selected server
        self._mcp_detail = QLabel("")
        self._mcp_detail.setWordWrap(True)
        self._mcp_detail.setStyleSheet(
            "background-color: #12141a; border: 1px solid #27272a; "
            "border-radius: 8px; padding: 12px; color: #a1a1aa; font-size: 12px;"
        )
        self._mcp_detail.setMinimumHeight(60)
        layout.addWidget(self._mcp_detail)

        self._mcp_list.currentRowChanged.connect(self._on_mcp_selection_changed)

        # Populate from current config
        self._mcp_configs: Dict[str, Dict] = dict(self._merged.get("mcps", {}) or {})
        self._refresh_mcp_list()

        layout.addStretch()
        scroll.setWidget(container)
        return scroll

    def _refresh_mcp_list(self) -> None:
        """Refresh the MCP server list widget from the in-memory dict."""
        self._mcp_list.clear()
        for name, cfg in self._mcp_configs.items():
            catalogue_entry = CATALOGUE_BY_NAME.get(name)
            if catalogue_entry:
                display = f"{catalogue_entry.display_name}  ({name})"
            else:
                display = f"🔌 {name}"
            self._mcp_list.addItem(display)
        if self._mcp_list.count() == 0:
            self._mcp_detail.setText("No MCP servers configured. Add one to extend Jarvis's capabilities.")
        else:
            self._mcp_list.setCurrentRow(0)

    def _on_mcp_selection_changed(self, row: int) -> None:
        """Update the detail panel when an MCP server is selected."""
        if row < 0 or row >= len(self._mcp_configs):
            self._mcp_detail.setText("")
            return
        name = list(self._mcp_configs.keys())[row]
        cfg = self._mcp_configs[name]
        command = cfg.get("command", "")
        args = " ".join(str(a) for a in cfg.get("args", []))
        env_keys = ", ".join(cfg.get("env", {}).keys()) if cfg.get("env") else "none"
        self._mcp_detail.setText(
            f"<b>Name:</b> {name}<br>"
            f"<b>Command:</b> {command}<br>"
            f"<b>Args:</b> {args}<br>"
            f"<b>Env vars:</b> {env_keys}"
        )

    def _on_mcp_add_catalogue(self) -> None:
        """Show a dialog to pick from the curated catalogue."""
        dlg = _MCPCatalogueDialog(self._mcp_configs, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            for entry, extra_env in dlg.selected_entries_with_env():
                self._mcp_configs[entry.name] = entry.to_config(extra_env=extra_env)
            self._refresh_mcp_list()

    def _on_mcp_add_custom(self) -> None:
        """Show a dialog to manually add an MCP server."""
        dlg = _MCPEditDialog(parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            name, cfg = dlg.get_result()
            if name:
                self._mcp_configs[name] = cfg
                self._refresh_mcp_list()

    def _on_mcp_edit(self) -> None:
        """Edit the selected MCP server."""
        row = self._mcp_list.currentRow()
        if row < 0:
            return
        name = list(self._mcp_configs.keys())[row]
        cfg = self._mcp_configs[name]
        dlg = _MCPEditDialog(name=name, config=cfg, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            new_name, new_cfg = dlg.get_result()
            if new_name:
                if new_name != name:
                    del self._mcp_configs[name]
                self._mcp_configs[new_name] = new_cfg
                self._refresh_mcp_list()

    def _on_mcp_remove(self) -> None:
        """Remove the selected MCP server."""
        row = self._mcp_list.currentRow()
        if row < 0:
            return
        name = list(self._mcp_configs.keys())[row]
        reply = QMessageBox.question(
            self, "🔌 Remove MCP Server",
            f"Remove '{name}'?\n\nYou can always re-add it later.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            del self._mcp_configs[name]
            self._refresh_mcp_list()

    # -- Value extraction ---------------------------------------------------

    def _get_value(self, fm: FieldMeta) -> Any:
        """Extract the current value from a widget."""
        w = self._widgets[fm.key]

        if fm.field_type == "bool":
            return w.isChecked()

        if fm.field_type == "int" and fm.nullable:
            if hasattr(w, '_check') and not w._check.isChecked():
                return None
            return w._spin.value()

        if fm.field_type == "int":
            return w.value()

        if fm.field_type == "float":
            return round(w.value(), 3)

        if fm.field_type in ("choice", "device"):
            val = w.currentData()
            # For sample_rate, convert back to int
            if fm.key == "sample_rate":
                try:
                    return int(val)
                except (TypeError, ValueError):
                    return 16000
            return val if val != "" else None

        if fm.field_type == "list":
            list_w = w._list_widget
            return [list_w.item(i).text() for i in range(list_w.count())]

        # str
        text = w.text().strip()
        if fm.nullable and text == "":
            return None
        return text

    # -- Actions ------------------------------------------------------------

    def _on_save(self) -> None:
        """Collect values from widgets and save to config.json."""
        # Start from existing config (preserves keys we don't show in UI)
        config = dict(self._current_config)

        for fm in FIELD_METADATA:
            if fm.category == "voice_control":
                # Handled by the custom voice control page below.
                continue
            if fm.field_type == "status":
                # Live display only, never a persisted config key.
                continue
            val = self._get_value(fm)
            default_val = self._defaults.get(fm.key)

            # Only write non-default values to keep config.json clean.
            if _is_default_value(val, default_val):
                config.pop(fm.key, None)
            else:
                config[fm.key] = val

        # Voice control is a custom page (mode + key). Remove any stale
        # values and omit defaults so config.json keeps the minimal-config
        # invariant.
        try:
            voice_values = self._get_voice_values()
            defaults = get_default_config()
            for _k in ("voice_control_mode", "push_to_talk_key", "push_to_talk_enabled",
                   "push_to_talk_global_capture", "push_to_talk_mode"):
                config.pop(_k, None)
            if voice_values:
                for _k, _v in voice_values.items():
                    if _v != defaults.get(_k):
                        config[_k] = _v
        except Exception:
            pass

        # Save MCP configs (empty dict = no MCPs, omit from config)
        if self._mcp_configs:
            config["mcps"] = dict(self._mcp_configs)
        else:
            config.pop("mcps", None)

        if _save_json(self._config_path, config):
            debug_log(f"settings saved to {self._config_path}", "settings")
            # Notify live theme manager.
            try:
                tm = ThemeManager.instance()
                tm.set_theme(
                    config.get("ui_theme", "dark_amber"),
                    config.get("ui_accent_color"),
                )
                _ct = (config.get("ui_core_theme") or config.get("core_theme")
                       or config.get("ai_core_theme"))
                if _ct:
                    tm.set_core_theme(_ct)
            except Exception:
                pass
            QMessageBox.information(
                self, "✅ Saved",
                "Settings saved. Theme applied immediately."
            )
            self.accept()
        else:
            QMessageBox.warning(
                self, "⚠️ Error",
                f"Could not save settings to:\n{self._config_path}"
            )

    def _on_reset(self) -> None:
        """Reset all fields to defaults."""
        reply = QMessageBox.question(
            self, "↩️ Reset to Defaults",
            "Reset all settings to their default values?\n\n"
            "This will overwrite your config.json.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self._merged = dict(self._defaults)
        self._current_config = {}

        # Refresh all widgets
        for fm in FIELD_METADATA:
            if fm.field_type == "status":
                continue
            self._set_widget_value(fm, self._defaults.get(fm.key))

        # Clear MCP configs
        self._mcp_configs = {}
        self._refresh_mcp_list()

        debug_log("settings reset to defaults", "settings")

    def _set_widget_value(self, fm: FieldMeta, value: Any) -> None:
        """Set a widget's value from a config value."""
        if fm.field_type == "status":
            return
        w = self._widgets.get(fm.key)
        if w is None:
            return

        if fm.field_type == "bool":
            w.setChecked(bool(value))

        elif fm.field_type == "int" and fm.nullable:
            has_val = value is not None
            w._check.setChecked(has_val)
            w._spin.setEnabled(has_val)
            try:
                w._spin.setValue(int(value) if has_val else 0)
            except (TypeError, ValueError):
                w._spin.setValue(0)

        elif fm.field_type == "int":
            try:
                w.setValue(int(value) if value is not None else 0)
            except (TypeError, ValueError):
                w.setValue(0)

        elif fm.field_type == "float":
            try:
                w.setValue(float(value) if value is not None else 0.0)
            except (TypeError, ValueError):
                w.setValue(0.0)

        elif fm.field_type in ("choice", "device"):
            cur_str = str(value) if value not in (None, "") else ""
            idx = w.findData(cur_str)
            if idx >= 0:
                w.setCurrentIndex(idx)

        elif fm.field_type == "list":
            list_w = w._list_widget
            list_w.clear()
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, str) and item.strip():
                        list_w.addItem(item.strip())

        else:  # str
            w.setText(str(value) if value not in (None, "") else "")


# ---------------------------------------------------------------------------
# MCP dialogue windows
# ---------------------------------------------------------------------------

class _MCPCatalogueDialog(QDialog):
    """Dialog for picking MCP servers from the curated catalogue."""

    def __init__(self, existing: Dict[str, Dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("📦 MCP Server Catalogue")
        self.setMinimumSize(480, 420)
        apply_theme(self)

        self._existing = existing
        self._checkboxes: Dict[str, QCheckBox] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        desc = QLabel("Select MCP servers to add. Already-configured servers are shown as checked.")
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #a1a1aa; font-size: 13px;")
        layout.addWidget(desc)

        # Node.js availability warning
        node_warning = QLabel(
            "⚠️  <b>Node.js not found.</b> Most MCP servers require Node.js. "
            "<a href='https://nodejs.org/' style='color: #f59e0b;'>Download Node.js</a> "
            "and restart Jarvis to use them."
        )
        node_warning.setOpenExternalLinks(True)
        node_warning.setWordWrap(True)
        node_warning.setStyleSheet(
            "background: rgba(239, 68, 68, 0.12);"
            "border: 1px solid rgba(239, 68, 68, 0.35);"
            "border-radius: 8px; padding: 10px 14px; color: #fca5a5; font-size: 12px;"
        )
        node_warning.setVisible(not self._is_node_available())
        layout.addWidget(node_warning)

        # Scrollable list of catalogue entries
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        inner = QWidget()
        inner_layout = QVBoxLayout(inner)
        inner_layout.setSpacing(8)

        for entry in CATALOGUE:
            card = QFrame()
            card.setObjectName("card")
            card_layout = QHBoxLayout(card)
            card_layout.setContentsMargins(12, 10, 12, 10)
            card_layout.setSpacing(12)

            cb = QCheckBox()
            already_added = entry.name in existing
            cb.setChecked(already_added)
            if already_added:
                cb.setEnabled(False)
                cb.setToolTip("Already configured")
            self._checkboxes[entry.name] = cb
            card_layout.addWidget(cb)

            text_layout = QVBoxLayout()
            text_layout.setSpacing(2)

            name_label = QLabel(entry.display_name)
            name_label.setStyleSheet("font-weight: bold; font-size: 14px;")
            text_layout.addWidget(name_label)

            desc_label = QLabel(entry.description)
            desc_label.setWordWrap(True)
            desc_label.setStyleSheet("color: #a1a1aa; font-size: 12px;")
            text_layout.addWidget(desc_label)

            if entry.needs_api_key:
                key_label = QLabel(f"🔑 Requires {entry.api_key_env_var}")
                key_label.setStyleSheet("color: #fbbf24; font-size: 11px;")
                text_layout.addWidget(key_label)

            card_layout.addLayout(text_layout, 1)
            inner_layout.addWidget(card)

        inner_layout.addStretch()
        scroll.setWidget(inner)
        layout.addWidget(scroll, 1)

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)
        add_btn = QPushButton("🔌 Add Selected")
        add_btn.setObjectName("primary")
        add_btn.clicked.connect(self._on_add)
        btn_layout.addWidget(add_btn)
        layout.addLayout(btn_layout)

    def _on_add(self) -> None:
        """Prompt for API keys if needed, then accept."""
        self._collected_env: Dict[str, Dict[str, str]] = {}
        for entry in self._selected_new_entries():
            if entry.needs_api_key and entry.api_key_env_var:
                key, ok = QInputDialog.getText(
                    self,
                    f"🔑 {entry.display_name} API Key",
                    f"Enter your {entry.api_key_env_var}:\n"
                    f"({entry.api_key_hint or ''})",
                )
                if ok and key.strip():
                    self._collected_env[entry.name] = {entry.api_key_env_var: key.strip()}
                else:
                    # User cancelled key entry — skip this entry
                    self._checkboxes[entry.name].setChecked(False)
                    continue
        self.accept()

    @staticmethod
    def _is_node_available() -> bool:
        """Check if Node.js (npx) is available on the system."""
        try:
            from jarvis.tools.external.mcp_client import _resolve_command
            _resolve_command("npx", os.environ.get("PATH", ""))
            return True
        except (FileNotFoundError, Exception):
            return False

    def _selected_new_entries(self) -> List[MCPEntry]:
        """Return catalogue entries the user selected (excluding already-configured)."""
        result = []
        for name, cb in self._checkboxes.items():
            if cb.isChecked() and cb.isEnabled():
                result.append(CATALOGUE_BY_NAME[name])
        return result

    def selected_entries_with_env(self) -> List[tuple]:
        """Return list of (MCPEntry, extra_env_dict) for each selected entry."""
        collected = getattr(self, "_collected_env", {})
        return [
            (entry, collected.get(entry.name, {}))
            for entry in self._selected_new_entries()
        ]


class _MCPEditDialog(QDialog):
    """Dialog for adding or editing a single MCP server configuration."""

    def __init__(self, name: str = "", config: Optional[Dict] = None, parent=None):
        super().__init__(parent)
        self._is_edit = bool(name)
        self.setWindowTitle("✏️ Edit MCP Server" if self._is_edit else "🔌 Add Custom MCP Server")
        self.setMinimumSize(440, 340)
        apply_theme(self)

        config = config or {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self._name_edit = QLineEdit(name)
        self._name_edit.setPlaceholderText("e.g. filesystem, my-server")
        if self._is_edit:
            self._name_edit.setEnabled(False)
        form.addRow("Name", self._name_edit)

        self._command_edit = QLineEdit(str(config.get("command", "")))
        self._command_edit.setPlaceholderText("e.g. npx, node, python")
        form.addRow("Command", self._command_edit)

        self._args_edit = QLineEdit(" ".join(str(a) for a in config.get("args", [])))
        self._args_edit.setPlaceholderText("e.g. -y @modelcontextprotocol/server-filesystem ~")
        self._args_edit.setToolTip("Space-separated arguments")
        form.addRow("Args", self._args_edit)

        env = config.get("env") or {}
        env_str = " ".join(f"{k}={v}" for k, v in env.items())
        self._env_edit = QLineEdit(env_str)
        self._env_edit.setPlaceholderText("e.g. API_KEY=abc123 (space-separated KEY=VALUE)")
        form.addRow("Env vars", self._env_edit)

        layout.addLayout(form)
        layout.addStretch()

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)
        save_btn = QPushButton("💾 Save")
        save_btn.setObjectName("primary")
        save_btn.clicked.connect(self._on_save)
        btn_layout.addWidget(save_btn)
        layout.addLayout(btn_layout)

    def _on_save(self) -> None:
        name = self._name_edit.text().strip()
        command = self._command_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "⚠️ Missing Name", "Please enter a server name.")
            return
        if not command:
            QMessageBox.warning(self, "⚠️ Missing Command", "Please enter a command.")
            return
        self.accept()

    def get_result(self) -> tuple:
        """Return (name, config_dict) from the dialog fields."""
        name = self._name_edit.text().strip()
        command = self._command_edit.text().strip()
        args_text = self._args_edit.text().strip()
        args = args_text.split() if args_text else []
        env_text = self._env_edit.text().strip()
        env = {}
        if env_text:
            for pair in env_text.split():
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    env[k] = v

        cfg = {"transport": "stdio", "command": command, "args": args}
        if env:
            cfg["env"] = env
        return name, cfg
