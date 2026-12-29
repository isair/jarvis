import os
import sys
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
from dotenv import load_dotenv


# ============================================================================
# SUPPORTED CHAT MODELS - Single Source of Truth
# ============================================================================
# This is the authoritative list of officially supported chat models.
# Other modules should import from here rather than defining their own lists.

# Exactly one chat model. LM Studio is the only chat provider and
# qwen3-0.6b is the only model Jarvis may load for chat.
# There is intentionally no fast/intent/router model and no fallback model.
SUPPORTED_CHAT_MODELS: Dict[str, Dict[str, str]] = {
    "qwen3-0.6b": {
        "openai_id": "qwen3-0.6b",
        "name": "Qwen 3 0.6B (LM Studio)",
        "description": "The single supported chat model; ~0.6B parameters",
        "size": "~0.6B",
        "vram": "1GB+",
    },
}

# The quality-first chat default; setup adapts it to the memory budget.
DEFAULT_CHAT_MODEL = "qwen3-0.6b"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
SUPPORTED_EMBEDDING_MODEL_IDS = (DEFAULT_EMBEDDING_MODEL,)
SUPPORTED_OPENAI_EMBEDDING_MODEL_IDS = ("nomic-ai/nomic-embed-text-v1.5",)
# Kept for call-site compatibility: every tier now uses the one chat model.
DEFAULT_FAST_MODEL = DEFAULT_CHAT_MODEL
SUPPORTED_FAST_MODEL_IDS = (DEFAULT_CHAT_MODEL,)


def get_model_recommendations(provider: str) -> dict[str, tuple[str, ...]]:
    """Model-family names for each role; names do not certify a server runtime."""
    if provider == "ollama":
        return {"Chat": tuple(SUPPORTED_CHAT_MODELS), "Fast": SUPPORTED_FAST_MODEL_IDS,
                "Embedding": SUPPORTED_EMBEDDING_MODEL_IDS}
    if provider == "openai_compatible":
        return {
            "Chat": tuple(info["openai_id"] for info in SUPPORTED_CHAT_MODELS.values()),
            "Fast": tuple(SUPPORTED_CHAT_MODELS[model]["openai_id"] for model in SUPPORTED_FAST_MODEL_IDS),
            "Embedding": SUPPORTED_OPENAI_EMBEDDING_MODEL_IDS,
        }
    return {"Chat": (), "Fast": (), "Embedding": ()}


def get_supported_model_ids() -> set[str]:
    """Get set of supported model IDs for quick lookup."""
    return set(SUPPORTED_CHAT_MODELS.keys())


def _default_dictation_hotkey() -> str:
    """Return the platform-appropriate default dictation hotkey.

    Aligned with WisprFlow defaults:
    - Windows: Ctrl+Win (pynput maps Win to ``cmd``)
    - macOS: Fn is not detectable by pynput, so use Ctrl+Option (WisprFlow
      fallback when Fn is unavailable)
    - Linux: Ctrl+Alt (mirrors macOS fallback)
    """
    if sys.platform == "win32":
        return "ctrl+cmd"
    elif sys.platform == "darwin":
        return "ctrl+alt"
    else:
        return "ctrl+alt"


def _default_db_path() -> str:
    base = Path.home() / ".local" / "share" / "jarvis"
    base.mkdir(parents=True, exist_ok=True)
    return str(base / "jarvis.db")


@dataclass(frozen=True)
class Settings:
    # Database & Storage
    db_path: str
    sqlite_vss_path: str | None

    # LLM & AI Models
    llm_provider: str  # "ollama" | "openai_compatible"
    llm_base_url: str
    llm_api_key: str
    llm_chat_model: str
    llm_thinking_enabled: bool
    embedding_provider: str  # "" (= same as llm_provider) | "ollama" | "openai_compatible"
    embedding_base_url: str
    embedding_api_key: str
    embedding_model: str
    # Disk-format aliases. Older config files name these fields, so they
    # stay readable here; the loader promotes their values into the
    # provider-aware fields above so everything inside the codebase reads
    # ``llm_*`` / ``embedding_*`` only.
    ollama_base_url: str
    ollama_embed_model: str
    ollama_chat_model: str
    llm_chat_timeout_sec: float
    llm_tools_timeout_sec: float
    # Tight deadline for the cheap distil passes used by memory_digest and
    # tool_result_digest. Separate from `llm_tools_timeout_sec` because
    # those paths run a small classification-shaped LLM call, not a
    # long-running tool — a 5-minute ceiling there would stall replies.
    llm_digest_timeout_sec: float
    llm_embedding_timeout_sec: float

    # Runtime flags
    use_stdin: bool
    voice_debug: bool

    # Text-to-Speech
    tts_enabled: bool
    tts_engine: str  # "piper" (default) or "chatterbox"
    tts_voice: str | None
    tts_rate: int | None  # Words per minute (WPM), 200=normal
    tts_home_assistant_url: str
    tts_home_assistant_entity_id: str
    tts_home_assistant_token_file: str
    tts_chatterbox_device: str  # "cuda", "auto", or "cpu" for Chatterbox
    tts_chatterbox_audio_prompt: str | None  # Path to audio file for voice cloning with Chatterbox
    tts_chatterbox_exaggeration: float  # Emotion exaggeration control (0.0-1.0+)
    tts_chatterbox_cfg_weight: float  # CFG weight for quality/speed trade-off

    # Piper TTS
    tts_piper_model_path: str | None  # Path to .onnx voice model
    tts_piper_speaker: int | None  # Speaker ID for multi-speaker models
    tts_piper_length_scale: float  # Speed: <1.0 faster, >1.0 slower
    tts_piper_noise_scale: float  # Audio variation
    tts_piper_noise_w: float  # Phoneme width variation
    tts_piper_sentence_silence: float  # Post-sentence silence in seconds

    # OpenRGB Peripheral Lighting
    rgb_enabled: bool
    rgb_host: str
    rgb_port: int
    rgb_devices: list[str]
    rgb_brightness: int
    rgb_animation_speed: float
    rgb_audio_reaction: bool
    rgb_test_mode: bool

    # Voice Input & Audio
    voice_device: str | None
    sample_rate: int
    voice_min_energy: float

    # Voice Collection & Timing
    voice_collect_seconds: float
    voice_max_collect_seconds: float

    # Wake Word Detection
    wake_word: str
    wake_aliases: list[str]
    wake_fuzzy_ratio: float
    stop_commands: list[str]
    stop_command_fuzzy_ratio: float
    shush_detection_enabled: bool
    shush_high_low_ratio: float
    shush_energy_floor: float
    shush_consecutive_frames: int

    # Whisper Speech Recognition
    whisper_model: str
    whisper_backend: str  # "auto", "mlx", or "faster-whisper"
    whisper_device: str  # "cuda", "auto", or "cpu" (only for faster-whisper)
    whisper_compute_type: str
    whisper_cpu_threads: int  # 0 = auto (capped at 4 physical-oriented threads)
    whisper_beam_size: int  # 1 = fast greedy decoding
    whisper_vad_filter: bool  # extra Whisper VAD; off when the app VAD/endpoint handles segmentation
    whisper_min_confidence: float
    whisper_no_speech_threshold: float
    whisper_min_audio_duration: float

    # Speech-to-Text Engine Selection
    stt_engine: str  # "vosk"/"auto" use Vosk only; "whisper" uses Whisper
    vosk_wyoming_host: str
    vosk_wyoming_port: int
    vosk_ha_url: str
    vosk_ha_entity: str
    vosk_language: str
    vosk_model: str
    vosk_timeout_sec: float
    vosk_fallback_to_whisper: bool  # deprecated/ignored; Vosk is exclusive

    # Voice Activity Detection (VAD)
    vad_enabled: bool
    vad_aggressiveness: int
    vad_frame_ms: int
    vad_pre_roll_ms: int
    endpoint_silence_ms: int
    max_utterance_ms: int
    tts_max_utterance_ms: int

    # UI/UX Features
    ui_theme: str  # "dark_amber", "dark_graphite", "dark_blue", "light"
    ui_accent_color: str  # hex color, e.g. "#f59e0b"
    ui_core_theme: str  # energy core theme id (see desktop_app.ai_core_widget.CORE_THEMES)
    core_theme: str  # alias for ui_core_theme
    ai_core_theme: str  # alias for ui_core_theme
    core_style: str  # alias for ui_core_theme
    energy_core: str  # alias for ui_core_theme
    reactor_theme: str  # alias for ui_core_theme
    ai_core_style: str  # alias for ui_core_theme
    ui_core: str  # alias for ui_core_theme
    ui_core_style: str  # alias for ui_core_theme
    ui_energy_core: str  # alias for ui_core_theme
    core: str  # alias for ui_core_theme
    style: str  # alias for ui_core_theme
    tune_enabled: bool
    voice_control_mode: str  # "wake_word" or "push_to_talk"
    push_to_talk_key: str  # Canonical key name, e.g. "Key.ctrl" (left/right control)
    push_to_talk_enabled: bool
    push_to_talk_global_capture: bool  # False uses app-focused Qt fallback
    push_to_talk_mode: str  # "auto", "hold" or "toggle"
    hot_window_enabled: bool
    hot_window_seconds: float
    low_power_mode: bool

    # Echo Detection
    echo_energy_threshold: float
    echo_tolerance: float

    # Use ``jarvis.llm.resolve_model(cfg, Tier.FAST)`` for classification.
    fast_model: str
    intent_judge_timeout_sec: float
    intent_judge_thinking_enabled: bool

    # Transcript Buffer - ambient speech context for intent judge
    transcript_buffer_duration_sec: float

    # Memory & Dialogue
    # Drives both the short-term memory window and forced diary update interval
    dialogue_memory_timeout: float
    memory_enrichment_max_results: int
    memory_enrichment_source: str  # "all", "diary", or "graph"
    # Tool-call + tool-result messages from prior replies in the hot window
    # are re-injected into the next turn so follow-ups can reuse them instead
    # of re-fetching. These knobs cap how many prior tool turns survive and
    # how much of each tool payload is retained (the fence markers of
    # UNTRUSTED WEB EXTRACT blocks are preserved on truncation).
    tool_carryover_max_turns: int
    tool_carryover_per_entry_chars: int
    # Distil diary + graph into a short relevance-filtered note via a cheap
    # LLM pass before injecting into the reply system prompt. When None
    # (the default), it auto-enables for SMALL models (≤7B) and stays off
    # for larger models that can handle raw dumps. Set explicitly to force.
    memory_digest_enabled: Optional[bool]
    # Distil raw tool-result payloads (e.g. webSearch extracts) into a
    # short, attributed fact note via a cheap LLM pass before appending
    # them as tool-role messages. When None (the default), it auto-enables
    # for SMALL models (≤7B) and stays off for larger models that ground
    # on the raw payload reliably. Set explicitly to force on/off.
    tool_result_digest_enabled: Optional[bool]

    # Agentic Loop
    agentic_max_turns: int
    tool_selection_strategy: str  # "all", "keyword", "embedding", or "llm"
    # Upper bound on toolSearchTool invocations per reply turn. The cap
    # prevents a small model from churning through the escape hatch forever
    # when no tool really fits.
    tool_search_max_calls: int
    # Whether the pre-loop planner is enabled. True = planner always runs;
    # False = planner never runs (legacy behaviour, with the
    # compound_query fallback still active). Default True — the planner
    # fails open to an empty plan so the cost of a miss is one cheap LLM
    # round-trip, and the upside is multi-step queries actually complete.
    planner_enabled: bool
    # Timeout for the planner LLM call. Short because the planner is on
    # the critical path — a long timeout would dominate first-token
    # latency for every query. Planner fails open on timeout.
    planner_timeout_sec: float
    # Phase 68: opt-in general intent resolver (default off). When enabled,
    # ambiguous/follow-up queries that got no deterministic tool hit are sent
    # to the chat model for a structured, schema-validated decision.
    intent_resolver_enabled: bool
    intent_resolver_timeout_sec: float
    intent_confidence_threshold: float

    # Location Services
    location_enabled: bool
    location_cache_minutes: int
    location_ip_address: str | None
    location_auto_detect: bool
    location_cgnat_resolve_public_ip: bool

    # Web Search
    web_search_enabled: bool
    # Optional Brave Search API key. When set, Brave is used as the primary
    # fallback when DuckDuckGo is rate-limited or returns no usable content.
    # Empty string means "not configured" — the tool then falls through to
    # the always-on Wikipedia fallback. Free tier is 2,000 queries/month.
    brave_search_api_key: str
    # Zero-config Wikipedia fallback toggle. When True (default), the tool
    # queries Wikipedia's REST summary API as a last resort before giving up
    # with the honest "blocked" envelope. Privacy-light (public API, no key,
    # no account) and language-aware via the Whisper-detected utterance
    # language.
    wikipedia_fallback_enabled: bool

    # Optional background child runs
    background_tasks_enabled: bool

    # Explicitly authorised local documents
    document_search_enabled: bool
    document_search_paths: list[str]

    # Optional instructions from explicitly authorised local skill folders
    skills_enabled: bool
    skills_paths: list[str]

    # Dictation (hold-to-dictate)
    dictation_enabled: bool
    dictation_hotkey: str
    dictation_filler_removal: bool
    dictation_thinking_enabled: bool
    dictation_custom_dictionary: list

    # MCP Integration
    mcps: Dict[str, Any]

    # Phase 20: optional embeddings (off by default) and Home Assistant
    # integration settings for local system actions.
    embeddings_enabled: bool
    home_assistant_url: str
    home_assistant_token_file: str
    home_assistant_light_entity: str
    # Phase 69: system-wide voice HUD shown during push-to-talk turns.
    # Defaults to on; can be disabled from the tray menu or config.
    voice_hud_enabled: bool = True
    jarvis_display_mode: str = "always_large"
    display_mode: str = "always_large"
    hud_display_mode: str = "always_large"
    small_jarvis_position: str = "bottom_right"
    small_position: str = "bottom_right"
    small_jarvis_corner: str = "bottom_right"



def is_voice_debug_enabled() -> bool:
    """Read the process diagnostic switch without configuration I/O."""
    return os.environ.get("JARVIS_VOICE_DEBUG", "0") == "1"


def get_config_path() -> Path:
    """Select the explicit override or normal per-user configuration file.

    Precedence: ``JARVIS_CONFIG_PATH``, then the XDG config, then the
    legacy ``~/.config/jarvis/config.json``. When ``XDG_CONFIG_HOME`` points
    at a root that has no ``jarvis/config.json`` (for example a sandboxed
    terminal) while the long-standing legacy config exists, use the legacy
    file instead of silently falling back to built-in defaults on the wrong
    endpoint. An explicit XDG config always wins.
    """
    override = os.environ.get("JARVIS_CONFIG_PATH")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        xdg_path = Path(xdg) / "jarvis" / "config.json"
        legacy_path = Path.home() / ".config" / "jarvis" / "config.json"
        if not xdg_path.exists() and legacy_path.exists():
            return legacy_path
        return xdg_path
    return Path.home() / ".config" / "jarvis" / "config.json"


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
    except Exception:
        pass
    return {}


def _save_json(path: Path, data: Dict[str, Any]) -> bool:
    """Save config data to JSON file. Returns True on success.

    Writes to a temp file in the same directory and ``os.replace()``s it
    over the target, so a crash mid-write leaves the existing config
    untouched instead of truncated.

    Restricts the saved file to ``0o600`` on POSIX so credentials in
    config (``llm_api_key``, ``embedding_api_key``, ``brave_search_api_key``)
    are not readable by other users on multi-user systems. ``chmod`` is a
    no-op on Windows but is wrapped in a try so platform quirks never
    fail the save.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            try:
                tmp_path.chmod(0o600)
            except OSError:
                pass
            os.replace(tmp_path, path)
        except Exception:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise
        return True
    except Exception:
        return False


def _migrate_config(cfg_path: Path, cfg_json: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply config migrations for version upgrades.

    Returns the (possibly modified) config dict.
    """
    modified = False

    # Get current migration version (0 if not set = pre-migration config)
    migration_version = cfg_json.get("_config_version", 0)

    # Migration v1: tts_engine "system" -> "piper"
    # Piper is now the default TTS with auto-download support.
    if migration_version < 1:
        if cfg_json.get("tts_engine") == "system":
            cfg_json["tts_engine"] = "piper"
            print("📢 Upgraded TTS engine: system → piper (neural voice with auto-download)", flush=True)
            print("   To revert: set \"tts_engine\": \"system\" in config.json", flush=True)
        cfg_json["_config_version"] = 1
        modified = True

    # Migration v2: promote any ``ollama_*`` keys on disk into the
    # provider-aware ``llm_*`` / ``embedding_*`` shape. Default
    # ``llm_provider`` is ``"ollama"`` so existing installs keep their
    # behaviour. The old keys are left in place on disk so a downgrade
    # to an older Jarvis build still finds them.
    if migration_version < 2:
        if "llm_provider" not in cfg_json:
            cfg_json["llm_provider"] = "ollama"
        ollama_url = cfg_json.get("ollama_base_url")
        if ollama_url and not cfg_json.get("llm_base_url"):
            cfg_json["llm_base_url"] = ollama_url
        chat_model = cfg_json.get("ollama_chat_model")
        if chat_model and not cfg_json.get("llm_chat_model"):
            cfg_json["llm_chat_model"] = chat_model
        embed_model = cfg_json.get("ollama_embed_model")
        if embed_model and not cfg_json.get("embedding_model"):
            cfg_json["embedding_model"] = embed_model
        cfg_json["_config_version"] = 2
        modified = True

    # Migration v3: fold the per-context model keys into the two-tier
    # model system. An explicitly chosen judge (or, failing that, router)
    # model becomes ``fast_model``; the old default value does not promote,
    # so default upgrades keep reaching existing installs. The retired keys
    # are removed — every fast-tier context reads ``fast_model`` now.
    if migration_version < 3:
        # Intent/router/evaluator models are gone: routing is deterministic
        # and every LLM context uses the single chat model. Remove retired
        # keys rather than promoting one of them to a second model.
        for dead_key in ("intent_judge_model", "tool_router_model",
                         "evaluator_model", "planner_model", "fast_model"):
            cfg_json.pop(dead_key, None)
        cfg_json["_config_version"] = 3
        modified = True

    # Save migrated config
    if modified:
        if _save_json(cfg_path, cfg_json):
            pass  # Silent success
        else:
            print("   ⚠️ Could not save config migration (using new settings in memory).", flush=True)

    return cfg_json


def load_config() -> Dict[str, Any]:
    """
    Load and return the merged configuration dictionary.

    Returns defaults merged with any values from the config file.
    Unlike load_settings(), this returns the raw dict instead of a Settings object.
    """
    cfg_path = get_config_path()
    cfg_json = _load_json(cfg_path)

    # Apply config migrations for version upgrades
    if cfg_json:
        cfg_json = _migrate_config(cfg_path, cfg_json)

    defaults = get_default_config()
    return {**defaults, **cfg_json}


def _ensure_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return [str(value)]


def _expand_path(value: Any) -> Optional[str]:
    """Normalise a user-supplied path setting: tilde-expanded string or None.

    User-authored config files and our docs use paths like
    "~/.local/share/jarvis/jarvis.db"; without expansion, mkdir creates or
    fails on a literal '~' directory and the daemon dies at boot (#467).
    """
    if value in (None, "", "null"):
        return None
    try:
        return str(Path(str(value)).expanduser())
    except Exception:
        return str(value)


def _expand_model_reference(value: Any) -> Optional[str]:
    """Normalise a model setting that may name a model rather than a file.

    A Whisper model is given as a size ("medium"), a Hugging Face repo ID
    ("owner/model"), or a directory on disk. Only the last is a path, and
    path normalisation would rewrite the repo ID's separator to a backslash
    on Windows, leaving an identifier the loader cannot resolve. Expansion
    therefore applies to what is recognisably a path and nothing else.
    """
    if value in (None, "", "null"):
        return None
    raw = str(value)
    try:
        is_a_path = raw.startswith("~") or Path(raw).is_absolute() or Path(raw).exists()
    except Exception:
        is_a_path = False
    return _expand_path(raw) if is_a_path else raw


def _ensure_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return value
    # Accept list of pairs like [{"name":..., ...}] and convert to dict by name if present
    try:
        if isinstance(value, list):
            out: Dict[str, Any] = {}
            for item in value:
                if isinstance(item, dict):
                    key = str(item.get("name")) if item.get("name") is not None else None
                    if key:
                        out[key] = {k: v for k, v in item.items() if k != "name"}
            if out:
                return out
    except Exception:
        pass
    return {}


def get_default_config() -> Dict[str, Any]:
    """Returns the default configuration values."""
    return {
        # Database & Storage
        "db_path": _default_db_path(),
        "sqlite_vss_path": None,

        # LLM & AI Models
        # LM Studio is the only chat LLM. The OpenAI-compatible base URL is
        # LM Studio's default server; there is no Ollama chat path and no
        # secondary/intent model. ``embedding_model`` is empty by default:
        # embeddings are opt-in and never loaded at startup.
        "llm_provider": "openai_compatible",
        "llm_base_url": "http://127.0.0.1:1234/v1",
        "llm_api_key": "",
        "llm_chat_model": DEFAULT_CHAT_MODEL,
        "embedding_provider": "",  # "" = same as llm_provider (unused by default)
        "embedding_base_url": "",
        "embedding_api_key": "",
        "embedding_model": "",
        "embeddings_enabled": False,
        "home_assistant_url": "http://homeassistant.local:8123",
        "home_assistant_token_file": "~/.config/jarvis/ha_token",
        "home_assistant_light_entity": "light.living_room",
        "ollama_base_url": "http://127.0.0.1:11434",
        "ollama_embed_model": DEFAULT_EMBEDDING_MODEL,
        "ollama_chat_model": DEFAULT_CHAT_MODEL,
        "llm_chat_timeout_sec": 180.0,
        "llm_tools_timeout_sec": 300.0,
        # Cheap distil passes should fail fast — a hung digest call would
        # block the reply loop per tool call, amplified by agentic turns.
        "llm_digest_timeout_sec": 8.0,
        "llm_embedding_timeout_sec": 60.0,

        # Runtime flags
        "use_stdin": False,
        "voice_hud_enabled": True,
        "jarvis_display_mode": "always_large",
        "display_mode": "always_large",
        "hud_display_mode": "always_large",
        "small_jarvis_position": "bottom_right",
        "small_position": "bottom_right",
        "small_jarvis_corner": "bottom_right",


        # Text-to-Speech
        "tts_enabled": True,
        "tts_engine": "home_assistant",  # Home Assistant Pico TTS (default)
        "tts_voice": None,
        "tts_rate": 200,  # Words per minute (WPM), 200=normal
        "tts_home_assistant_url": "http://homeassistant.local:8123",
        "tts_home_assistant_entity_id": "tts.pico_tts",
        "tts_home_assistant_token_file": "~/.config/jarvis/ha_token",
        "tts_chatterbox_device": "cuda",  # "cuda" (recommended), "auto", or "cpu"
        "tts_chatterbox_audio_prompt": None,  # Path to audio file for voice cloning
        "tts_chatterbox_exaggeration": 0.5,  # Emotion exaggeration (0.0-1.0+)
        "tts_chatterbox_cfg_weight": 0.5,  # CFG weight for quality/speed trade-off

        # Piper TTS
        "tts_piper_model_path": None,  # Path to .onnx voice model
        "tts_piper_speaker": None,  # Speaker ID for multi-speaker models
        "tts_piper_length_scale": 0.65,  # Speed: <1.0 faster, >1.0 slower (0.65 = ~30% faster)
        "tts_piper_noise_scale": 0.8,  # Audio variation (higher = more expressive)
        "tts_piper_noise_w": 1.0,  # Phoneme width variation (higher = more lively)
        "tts_piper_sentence_silence": 0.2,  # Post-sentence silence in seconds

        # Voice Input & Audio
        "voice_device": None,
        "sample_rate": 16000,
        "voice_min_energy": 0.02,

        # Voice Collection & Timing
        "voice_collect_seconds": 4.5,
        "voice_max_collect_seconds": 180.0,

        # Wake Word Detection
        "wake_word": "jarvis",
        "wake_aliases": ["joris", "charis", "chavis", "jar is", "jaivis", "jervis", "jarvus", "jarviz", "javis", "jairus", "jarryst", "chyrus"],
        "wake_fuzzy_ratio": 0.78,

        # Whisper Speech Recognition
        "whisper_model": "tiny",
        "whisper_backend": "auto",  # "auto" (MLX on Apple Silicon, else faster-whisper), "mlx", or "faster-whisper"
        "whisper_device": "auto",  # "cuda" (recommended if available), "auto", or "cpu" (only for faster-whisper)
        "whisper_compute_type": "int8",
        "whisper_cpu_threads": 0,  # 0 = auto (min(4, cpu_count))
        "whisper_beam_size": 1,  # fast greedy decoding
        "whisper_vad_filter": False,  # app VAD/endpoint handles segmentation by default
        "whisper_min_confidence": 0.3,  # Filter low-confidence segments (hallucinations)
        "whisper_no_speech_threshold": 0.5,  # Hard cutoff: reject segments where no_speech_prob >= this
        "whisper_min_audio_duration": 0.15,

        # Speech-to-Text Engine
        "stt_engine": "vosk",  # "vosk", "whisper", or "auto"
        "vosk_wyoming_host": "homeassistant.local",
        "vosk_wyoming_port": 10400,
        "vosk_ha_url": "http://homeassistant.local:8123",
        "vosk_ha_entity": "stt.vosk",
        "vosk_language": "de",
        "vosk_model": "vosk-model-small-de-0.15",
        "vosk_timeout_sec": 10.0,
        "vosk_fallback_to_whisper": False,

        # Voice Activity Detection (VAD)
        "vad_enabled": True,
        "vad_aggressiveness": 2,
        "vad_frame_ms": 20,
        "vad_pre_roll_ms": 240,
        "endpoint_silence_ms": 800,
        "max_utterance_ms": 12000,
        "tts_max_utterance_ms": 3000,  # Shorter timeout during TTS for quick stop detection

        # UI/UX Features
        "tune_enabled": True,
        "voice_control_mode": "wake_word",
        "push_to_talk_key": "Key.ctrl",
        "push_to_talk_enabled": False,
        "push_to_talk_global_capture": True,
        "push_to_talk_mode": "auto",

        # OpenRGB Peripheral Lighting (Phase 31)
        # RGB lighting is optional; disabled by default. When enabled,
        # Jarvis drives selected devices via the OpenRGB SDK. Core color
        # is taken from the active core theme (see ui_core_theme etc.).
        "rgb_enabled": False,
        "rgb_host": "127.0.0.1",
        "rgb_port": 6742,
        "rgb_devices": [],  # list of name fragments, e.g. ["HyperX", "ROCCAT"]
        "rgb_brightness": 80,  # 0-100
        "rgb_animation_speed": 1.0,  # 0.5-2.0
        "rgb_audio_reaction": True,
        "rgb_test_mode": False,
        "rgb_base_color": "#ef4444",  # Default Crimson, synced to core theme
        "ui_theme": "dark_amber",
        "ui_accent_color": "#f59e0b",
        "ui_core_theme": "classic_amber",
        "core_theme": "classic_amber",
        "ai_core_theme": "classic_amber",
        "core_style": "classic_amber",
        "energy_core": "classic_amber",
        "reactor_theme": "classic_amber",
        "ai_core_style": "classic_amber",
        "ui_core": "classic_amber",
        "ui_core_style": "classic_amber",
        "ui_energy_core": "classic_amber",
        "core": "classic_amber",
        "style": "classic_amber",
        "hot_window_enabled": True,
        "hot_window_seconds": 3.0,
        "low_power_mode": False,
        "echo_energy_threshold": 2.0,
        "echo_tolerance": 0.3,  # Time tolerance for echo detection timing

        # Intent Judge (LLM-based intent classification)
        # Always used when available, falls back to simple wake word detection
        "llm_thinking_enabled": False,  # Enable thinking/reasoning mode for chat (slower but may improve quality)
        # Fast tier: the small, quick model behind real-time work (voice
        # intent, tool routing, quick classifications). Empty = automatic:
        # DEFAULT_FAST_MODEL on the Ollama chat path, the chat model on an
        # OpenAI-compatible provider.
        # Reserved for compatibility with old configs; always equals the
        # chat model. Intent judging is deterministic and has no model.
        "fast_model": "",
        "intent_judge_timeout_sec": 6.0,
        "intent_judge_thinking_enabled": False,

        # Transcript Buffer - used for both retention and context passed to intent judge
        # 120s (2 min) provides enough ambient speech context for intent judging
        # in group conversations. Separate from dialogue memory.
        "transcript_buffer_duration_sec": 120.0,

        # Memory & Dialogue
        # dialogue_memory_timeout drives the short-term memory window AND the forced
        # diary update interval. After a diary update, enrichment retrieves older context.
        "dialogue_memory_timeout": 300.0,
        "memory_enrichment_max_results": 3,
        "memory_enrichment_source": "all",  # "all", "diary", or "graph"
        # Tool carryover: cap re-injected prior tool turns + chars per entry.
        "tool_carryover_max_turns": 2,
        "tool_carryover_per_entry_chars": 1200,
        # None = auto (on for small models ≤7B, off for large). Set true/false to force.
        "memory_digest_enabled": None,
        # Distil raw tool results (e.g. webSearch extracts) into a short
        # attributed fact note for small models. Defaults to off: the extra
        # None = auto (on for small models ≤7B, off for large). Set true/false to force.
        # Auto-on for small models mitigates fetch_web_page's 50k-char payloads
        # blowing the 8192 num_ctx window before the main model sees them.
        "tool_result_digest_enabled": None,

        # Agentic Loop
        "agentic_max_turns": 8,
        # Deterministic keyword routing by default. LLM routing is removed;
        # simple commands must never reach LM Studio.
        "tool_selection_strategy": "keyword",
        # Cap the number of toolSearchTool invocations per reply.
        "tool_search_max_calls": 3,
        # Planning and step resolution both use the chat model.
        "planner_enabled": True,
        "planner_timeout_sec": 3.0,
        # Phase 68: general intent resolver. Disabled by default; deterministic
        # routing and the existing planner remain the default behaviour.
        "intent_resolver_enabled": False,
        "intent_resolver_timeout_sec": 8.0,
        "intent_confidence_threshold": 0.55,

        # Stop Commands
        "stop_commands": ["stop", "quiet", "shush", "silence", "enough", "shut up"],
        "stop_command_fuzzy_ratio": 0.8,

        # Acoustic Shush Detection (spectral fricative detector)
        "shush_detection_enabled": True,
        "shush_high_low_ratio": 3.0,
        "shush_energy_floor": 0.002,
        "shush_consecutive_frames": 15,

        # Location Services
        "location_enabled": True,
        "location_cache_minutes": 60,
        "location_ip_address": None,
        "location_auto_detect": True,
        # When behind CGNAT (100.64.0.0/10), attempt a privacy-light external DNS query to discover true public IP.
        # Uses a single OpenDNS resolver lookup of myip.opendns.com over DNS (no HTTP services). Disable to avoid any external request.
        "location_cgnat_resolve_public_ip": True,

        # Web Search
        "web_search_enabled": True,
        "brave_search_api_key": "",
        "wikipedia_fallback_enabled": True,
        "background_tasks_enabled": False,
        "document_search_enabled": False,
        "document_search_paths": [],
        "skills_enabled": False,
        "skills_paths": [],

        # Dictation (hold-to-dictate, WisprFlow-like)
        "dictation_enabled": True,
        "dictation_hotkey": _default_dictation_hotkey(),
        "dictation_filler_removal": False,
        "dictation_thinking_enabled": False,  # Enable thinking for dictation filler removal (adds latency)
        "dictation_custom_dictionary": [],

        # MCP Integration (external servers Jarvis can use). No defaults.
        "mcps": {},
    }


def export_example_config(include_db_path: bool = False) -> Dict[str, Any]:
    """Returns example config suitable for JSON export (with adjusted db_path)."""
    config = get_default_config().copy()
    if not include_db_path:
        # Use a user-friendly path for examples
        config["db_path"] = "~/.local/share/jarvis/jarvis.db"
    return config


def load_settings() -> Settings:
    # Load environment for debug toggles and optional config file path only
    load_dotenv(override=False)

    # Resolve config path
    cfg_path = get_config_path()
    cfg_dir = cfg_path.parent
    try:
        cfg_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    # Load JSON configuration (non-debug settings)
    cfg_json = _load_json(cfg_path)

    # Apply config migrations for version upgrades
    if cfg_json:
        cfg_json = _migrate_config(cfg_path, cfg_json)

    # Get defaults and merge with JSON (JSON wins)
    defaults = get_default_config()
    merged: Dict[str, Any] = {**defaults, **cfg_json}

    # Build Settings. Some fields support env var overrides.
    # Env overrides: JARVIS_VOICE_DEBUG, JARVIS_WHISPER_BACKEND
    voice_debug = is_voice_debug_enabled()

    # Normalize/convert fields
    db_path = _expand_path(merged.get("db_path")) or _default_db_path()
    sqlite_vss_path = _expand_path(merged.get("sqlite_vss_path"))

    ollama_base_url = str(merged.get("ollama_base_url"))
    ollama_embed_model = str(merged.get("ollama_embed_model"))
    ollama_chat_model = str(merged.get("ollama_chat_model"))

    # Provider-aware fields. The two field sets are per-provider: the
    # ``ollama_*`` fields are authoritative when the provider is Ollama,
    # the ``llm_*`` / ``embedding_*`` fields when it is OpenAI-compatible.
    # Resolving the active model this way (rather than a blanket
    # ``llm_chat_model or ollama_chat_model``) keeps the Ollama model
    # picker — which writes ``ollama_chat_model`` — authoritative on the
    # Ollama path, so a stale ``llm_chat_model`` (e.g. promoted by the v2
    # migration) can never shadow it.
    llm_provider = str(merged.get("llm_provider", "openai_compatible") or "openai_compatible").strip().lower()
    if llm_provider not in ("openai_compatible", "ollama"):
        llm_provider = "openai_compatible"
    if llm_provider == "ollama":
        # Ollama is retained only as an explicit legacy/embedding override.
        llm_base_url = str(merged.get("llm_base_url", "") or "").strip() or ollama_base_url
    else:
        llm_base_url = str(merged.get("llm_base_url", "") or "").strip() or "http://127.0.0.1:1234/v1"
    llm_api_key = str(merged.get("llm_api_key", "") or "").strip()
    if llm_provider == "openai_compatible":
        llm_chat_model = str(merged.get("llm_chat_model", "") or "").strip() or DEFAULT_CHAT_MODEL
    else:
        llm_chat_model = str(merged.get("llm_chat_model", "") or "").strip() or ollama_chat_model or DEFAULT_CHAT_MODEL
    embedding_provider_raw = str(merged.get("embedding_provider", "") or "").strip().lower()
    if embedding_provider_raw not in ("", "ollama", "openai_compatible"):
        embedding_provider_raw = ""
    embedding_provider = embedding_provider_raw
    embedding_base_url = str(merged.get("embedding_base_url", "") or "").strip()
    embedding_api_key = str(merged.get("embedding_api_key", "") or "").strip()
    embeddings_enabled = bool(merged.get("embeddings_enabled", False))
    # Effective embedding provider inherits the chat provider when unset.
    _effective_embed_provider = embedding_provider or llm_provider
    embedding_model = str(merged.get("embedding_model", "") or "").strip()
    if not embeddings_enabled:
        embedding_model = ""
    use_stdin = bool(merged.get("use_stdin", False))
    tts_enabled = bool(merged.get("tts_enabled", True))
    tts_engine = str(merged.get("tts_engine", "home_assistant")).lower()
    if tts_engine not in ("piper", "chatterbox", "home_assistant"):
        tts_engine = "home_assistant"  # Default to Home Assistant Pico TTS
    tts_voice_val = merged.get("tts_voice")
    tts_voice = None if tts_voice_val in (None, "", "null") else str(tts_voice_val)
    tts_rate_val = merged.get("tts_rate")
    try:
        tts_rate = None if tts_rate_val in (None, "", "null") else int(tts_rate_val)
    except Exception:
        tts_rate = None
    tts_home_assistant_url = str(
        merged.get("tts_home_assistant_url", "http://homeassistant.local:8123")
    ).rstrip("/")
    tts_home_assistant_entity_id = str(
        merged.get(
            "tts_home_assistant_entity_id",
            "tts.pico_tts",
        )
    ).strip()
    tts_home_assistant_token_file = _expand_path(
        merged.get(
            "tts_home_assistant_token_file",
            "~/.config/jarvis/ha_token",
        )
    ) or "~/.config/jarvis/ha_token"
    tts_chatterbox_device = str(merged.get("tts_chatterbox_device", "cuda")).lower()
    if tts_chatterbox_device not in ("cuda", "auto", "cpu"):
        tts_chatterbox_device = "cuda"  # Default to cuda if invalid value
    tts_chatterbox_audio_prompt = _expand_path(merged.get("tts_chatterbox_audio_prompt"))
    tts_chatterbox_exaggeration = float(merged.get("tts_chatterbox_exaggeration", 0.5))
    tts_chatterbox_cfg_weight = float(merged.get("tts_chatterbox_cfg_weight", 0.5))

    # Piper TTS settings
    tts_piper_model_path = _expand_path(merged.get("tts_piper_model_path"))
    tts_piper_speaker_val = merged.get("tts_piper_speaker")
    try:
        tts_piper_speaker = None if tts_piper_speaker_val in (None, "", "null") else int(tts_piper_speaker_val)
    except Exception:
        tts_piper_speaker = None
    tts_piper_length_scale = float(merged.get("tts_piper_length_scale", 0.65))
    tts_piper_noise_scale = float(merged.get("tts_piper_noise_scale", 0.8))
    tts_piper_noise_w = float(merged.get("tts_piper_noise_w", 1.0))
    tts_piper_sentence_silence = float(merged.get("tts_piper_sentence_silence", 0.2))

    voice_device_val = merged.get("voice_device")
    voice_device = None if voice_device_val in (None, "", "default", "system") else str(voice_device_val)
    voice_collect_seconds = float(merged.get("voice_collect_seconds", 2.5))
    voice_max_collect_seconds = float(merged.get("voice_max_collect_seconds", 60.0))
    wake_word = str(merged.get("wake_word", "jarvis")).strip().lower()
    wake_aliases = [a.strip().lower() for a in _ensure_list(merged.get("wake_aliases")) if a.strip()]
    wake_fuzzy_ratio = float(merged.get("wake_fuzzy_ratio", 0.78))
    whisper_model = _expand_model_reference(merged.get("whisper_model")) or "medium"
    whisper_backend = os.environ.get("JARVIS_WHISPER_BACKEND", "").lower() or str(merged.get("whisper_backend", "auto")).lower()
    if whisper_backend not in ("auto", "mlx", "faster-whisper"):
        whisper_backend = "auto"
    whisper_device = str(merged.get("whisper_device", "auto")).lower()
    if whisper_device not in ("cuda", "auto", "cpu"):
        whisper_device = "auto"
    whisper_compute_type = str(merged.get("whisper_compute_type", "int8"))
    whisper_cpu_threads = int(merged.get("whisper_cpu_threads", 0) or 0)
    whisper_beam_size = int(merged.get("whisper_beam_size", 1) or 1)
    whisper_vad_filter = bool(merged.get("whisper_vad_filter", False))
    voice_min_energy = float(merged.get("voice_min_energy", 0.02))
    vad_enabled = bool(merged.get("vad_enabled", True))
    vad_aggressiveness = int(merged.get("vad_aggressiveness", 2))
    vad_frame_ms = int(merged.get("vad_frame_ms", 20))
    vad_pre_roll_ms = int(merged.get("vad_pre_roll_ms", 240))
    endpoint_silence_ms = int(merged.get("endpoint_silence_ms", 800))
    max_utterance_ms = int(merged.get("max_utterance_ms", 12000))
    tts_max_utterance_ms = int(merged.get("tts_max_utterance_ms", 3000))
    sample_rate = int(merged.get("sample_rate", 16000))
    tune_enabled = bool(merged.get("tune_enabled", True))
    voice_control_mode = str(merged.get("voice_control_mode", "wake_word")).strip().lower()
    if voice_control_mode in ("ptt", "push_to_talk", "push-to-talk", "pushtotealk"):
        voice_control_mode = "push_to_talk"
    elif voice_control_mode not in ("wake_word", "wakeword", "wake-word"):
        voice_control_mode = "wake_word"
    push_to_talk_key = str(merged.get("push_to_talk_key", "Key.ctrl"))
    push_to_talk_mode = str(merged.get("push_to_talk_mode", "auto"))
    push_to_talk_enabled = bool(merged.get("push_to_talk_enabled", False))
    push_to_talk_global_capture = bool(merged.get("push_to_talk_global_capture", True))
    hot_window_enabled = bool(merged.get("hot_window_enabled", True))
    hot_window_seconds = float(merged.get("hot_window_seconds", 3.0))

    # UI Theme
    ui_theme = str(merged.get("ui_theme", "dark_amber"))
    if ui_theme not in ("dark_amber", "dark_graphite", "dark_blue", "light"):
        ui_theme = "dark_amber"
    ui_accent_color = str(merged.get("ui_accent_color", "#f59e0b"))
    _core_theme_aliases = ("ui_core_theme", "ui_core", "ui_core_style", "ui_energy_core", "core_theme", "ai_core_theme", "core_style", "energy_core", "reactor_theme", "ai_core_style", "core", "style")
    _raw_core = ""
    for _k in _core_theme_aliases:
        _v = merged.get(_k)
        if _v:
            _raw_core = str(_v)
            break
    if not _raw_core:
        _raw_core = str(merged.get("ui_core_theme", "classic_amber"))
    _valid_cores = {"classic_amber", "arc_reactor", "plasma_violet", "emerald_pulse",
                    "crimson_core", "frost_ice", "golden_sun", "neon_magenta",
                    "void_purple", "solar_flare"}
    if _raw_core not in _valid_cores:
        # try slugify
        _slug = _raw_core.lower().replace(" ", "_").replace("-", "_")
        _raw_core = _slug if _slug in _valid_cores else "classic_amber"
    ui_core_theme = _raw_core
    core_theme = ui_core_theme
    ai_core_theme = ui_core_theme

    _display_aliases = ("jarvis_display_mode", "display_mode", "hud_display_mode")
    _raw_display = ""
    for _k in _display_aliases:
        _v = merged.get(_k)
        if _v:
            _raw_display = str(_v)
            break
    if not _raw_display:
        _raw_display = "always_large"
    _valid_display = {"always_large", "small_while_thinking", "always_small"}
    if _raw_display not in _valid_display:
        _raw_display = "always_large"
    jarvis_display_mode = _raw_display
    display_mode = jarvis_display_mode
    hud_display_mode = jarvis_display_mode
    hud_display_mode = jarvis_display_mode

    _position_aliases = ("small_jarvis_position", "small_position", "small_jarvis_corner")
    _raw_position = ""
    for _k in _position_aliases:
        _v = merged.get(_k)
        if _v:
            _raw_position = str(_v)
            break
    if not _raw_position:
        _raw_position = "bottom_right"
    _valid_positions = {"bottom_left", "bottom_right"}
    if _raw_position not in _valid_positions:
        _raw_position = "bottom_right"
    small_jarvis_position = _raw_position
    small_position = small_jarvis_position
    small_jarvis_corner = small_jarvis_position

    low_power_mode = bool(merged.get("low_power_mode", False))
    echo_energy_threshold = float(merged.get("echo_energy_threshold", 2.0))
    echo_tolerance = float(merged.get("echo_tolerance", 0.3))

    # There is no fast/intent model: every LLM context uses the single chat
    # model. A stale fast_model value from older configs must not trigger a
    # second model load.
    fast_model = llm_chat_model
    intent_judge_timeout_sec = float(merged.get("intent_judge_timeout_sec", 6.0))

    # Transcript Buffer - ambient speech context for intent judge (separate from dialogue)
    transcript_buffer_duration_sec = float(merged.get("transcript_buffer_duration_sec", 120.0))

    # Dialogue memory window and forced diary update share this duration
    dialogue_memory_timeout = float(merged.get("dialogue_memory_timeout", 300.0))
    memory_enrichment_max_results = int(merged.get("memory_enrichment_max_results", 3))
    memory_enrichment_source = str(merged.get("memory_enrichment_source", "all")).lower()
    if memory_enrichment_source not in ("all", "diary", "graph"):
        memory_enrichment_source = "all"
    tool_carryover_max_turns = max(0, int(merged.get("tool_carryover_max_turns", 2)))
    tool_carryover_per_entry_chars = max(200, int(merged.get("tool_carryover_per_entry_chars", 1200)))
    _digest_raw = merged.get("memory_digest_enabled", None)
    memory_digest_enabled: Optional[bool]
    if _digest_raw is None:
        memory_digest_enabled = None
    else:
        memory_digest_enabled = bool(_digest_raw)
    _tool_digest_raw = merged.get("tool_result_digest_enabled", None)
    tool_result_digest_enabled: Optional[bool]
    if _tool_digest_raw is None:
        tool_result_digest_enabled = None
    else:
        tool_result_digest_enabled = bool(_tool_digest_raw)
    agentic_max_turns = int(merged.get("agentic_max_turns", 8))
    tool_selection_strategy = str(merged.get("tool_selection_strategy", "keyword")).lower()
    if tool_selection_strategy not in ("all", "keyword"):
        # LLM/embedding routing was removed; keyword selection is the only
        # non-LLM path and the deterministic router handles simple commands.
        tool_selection_strategy = "keyword"
    planner_enabled = bool(merged.get("planner_enabled", True))
    try:
        planner_timeout_sec = float(merged.get("planner_timeout_sec", 3.0))
    except (TypeError, ValueError):
        planner_timeout_sec = 3.0
    intent_resolver_enabled = bool(merged.get("intent_resolver_enabled", False))
    try:
        intent_resolver_timeout_sec = float(merged.get("intent_resolver_timeout_sec", 8.0))
    except (TypeError, ValueError):
        intent_resolver_timeout_sec = 8.0
    try:
        intent_confidence_threshold = float(merged.get("intent_confidence_threshold", 0.55))
    except (TypeError, ValueError):
        intent_confidence_threshold = 0.55
    intent_confidence_threshold = max(0.0, min(1.0, intent_confidence_threshold))
    try:
        tool_search_max_calls = int(merged.get("tool_search_max_calls", 3))
    except (TypeError, ValueError):
        tool_search_max_calls = 3
    if tool_search_max_calls < 0:
        tool_search_max_calls = 0
    location_enabled = bool(merged.get("location_enabled", True))
    location_cache_minutes = int(merged.get("location_cache_minutes", 60))
    location_ip_address_val = merged.get("location_ip_address")
    location_ip_address = None if location_ip_address_val in (None, "", "null") else str(location_ip_address_val)
    location_auto_detect = bool(merged.get("location_auto_detect", True))
    location_cgnat_resolve_public_ip = bool(merged.get("location_cgnat_resolve_public_ip", True))
    web_search_enabled = bool(merged.get("web_search_enabled", True))
    brave_search_api_key = str(merged.get("brave_search_api_key", "") or "").strip()
    wikipedia_fallback_enabled = bool(merged.get("wikipedia_fallback_enabled", True))
    background_tasks_enabled = merged["background_tasks_enabled"] is True
    skills_enabled = merged['skills_enabled'] is True
    raw_skill_paths = merged['skills_paths']
    skills_paths = [path.strip() for path in raw_skill_paths
                    if isinstance(path, str) and path.strip()] if isinstance(raw_skill_paths, list) else []
    document_search_enabled = bool(merged.get("document_search_enabled", False))
    raw_document_paths = merged.get("document_search_paths", [])
    document_search_paths = [path.strip() for path in raw_document_paths
                             if isinstance(path, str) and path.strip()] if isinstance(raw_document_paths, list) else []
    dictation_enabled = bool(merged.get("dictation_enabled", True))
    dictation_hotkey = str(merged.get("dictation_hotkey", _default_dictation_hotkey())).strip()
    dictation_filler_removal = bool(merged.get("dictation_filler_removal", False))
    raw_dict = merged.get("dictation_custom_dictionary", [])
    dictation_custom_dictionary = list(raw_dict) if isinstance(raw_dict, list) else []
    mcps = _ensure_dict(merged.get("mcps"))
    whisper_min_confidence = float(merged.get("whisper_min_confidence", 0.4))
    whisper_no_speech_threshold = float(merged.get("whisper_no_speech_threshold", 0.5))
    whisper_min_audio_duration = float(merged.get("whisper_min_audio_duration", 0.3))

    # Speech-to-Text Engine
    stt_engine = str(merged.get("stt_engine", "vosk")).lower()
    if stt_engine not in ("vosk", "whisper", "auto"):
        stt_engine = "vosk"
    vosk_wyoming_host = str(merged.get("vosk_wyoming_host", "homeassistant.local"))
    vosk_wyoming_port = int(merged.get("vosk_wyoming_port", 10400))
    vosk_ha_url = str(merged.get("vosk_ha_url", "http://homeassistant.local:8123"))
    vosk_ha_entity = str(merged.get("vosk_ha_entity", "stt.vosk"))
    vosk_language = str(merged.get("vosk_language", "de"))
    vosk_model = str(merged.get("vosk_model", "vosk-model-small-de-0.15"))
    vosk_timeout_sec = float(merged.get("vosk_timeout_sec", 10.0))
    vosk_fallback_to_whisper = bool(merged.get("vosk_fallback_to_whisper", False))

    llm_chat_timeout_sec = float(merged.get("llm_chat_timeout_sec", 180.0))
    llm_tools_timeout_sec = float(merged.get("llm_tools_timeout_sec", 300.0))
    llm_digest_timeout_sec = float(merged.get("llm_digest_timeout_sec", 8.0))
    llm_embedding_timeout_sec = float(merged.get("llm_embedding_timeout_sec", 60.0))

    return Settings(
        # Database & Storage
        db_path=db_path,
        sqlite_vss_path=sqlite_vss_path,

        # LLM & AI Models — provider-aware
        llm_provider=llm_provider,
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        llm_chat_model=llm_chat_model,
        llm_thinking_enabled=bool(merged["llm_thinking_enabled"]),
        embedding_provider=embedding_provider,
        embedding_base_url=embedding_base_url,
        embedding_api_key=embedding_api_key,
        embedding_model=embedding_model,
        ollama_base_url=ollama_base_url,
        ollama_embed_model=ollama_embed_model,
        ollama_chat_model=ollama_chat_model,
        llm_chat_timeout_sec=llm_chat_timeout_sec,
        llm_tools_timeout_sec=llm_tools_timeout_sec,
        llm_digest_timeout_sec=llm_digest_timeout_sec,
        llm_embedding_timeout_sec=llm_embedding_timeout_sec,

        # Runtime flags
        use_stdin=use_stdin,
        voice_hud_enabled=bool(merged.get("voice_hud_enabled", True)),
        voice_debug=voice_debug,

        # Text-to-Speech
        tts_enabled=tts_enabled,
        tts_engine=tts_engine,
        tts_voice=tts_voice,
        tts_rate=tts_rate,
        tts_home_assistant_url=tts_home_assistant_url,
        tts_home_assistant_entity_id=tts_home_assistant_entity_id,
        tts_home_assistant_token_file=tts_home_assistant_token_file,
        tts_chatterbox_device=tts_chatterbox_device,
        tts_chatterbox_audio_prompt=tts_chatterbox_audio_prompt,
        tts_chatterbox_exaggeration=tts_chatterbox_exaggeration,
        tts_chatterbox_cfg_weight=tts_chatterbox_cfg_weight,

        # Piper TTS
        tts_piper_model_path=tts_piper_model_path,
        tts_piper_speaker=tts_piper_speaker,
        tts_piper_length_scale=tts_piper_length_scale,
        tts_piper_noise_scale=tts_piper_noise_scale,
        tts_piper_noise_w=tts_piper_noise_w,
        tts_piper_sentence_silence=tts_piper_sentence_silence,

        # OpenRGB Peripheral Lighting
        rgb_enabled=bool(merged.get("rgb_enabled", False)),
        rgb_host=str(merged.get("rgb_host", "127.0.0.1")),
        rgb_port=int(merged.get("rgb_port", 6742)),
        rgb_devices=_ensure_list(merged.get("rgb_devices") or []),
        rgb_brightness=int(merged.get("rgb_brightness", 80)),
        rgb_animation_speed=float(merged.get("rgb_animation_speed", 1.0)),
        rgb_audio_reaction=bool(merged.get("rgb_audio_reaction", True)),
        rgb_test_mode=bool(merged.get("rgb_test_mode", False)),

        # Voice Input & Audio
        voice_device=voice_device,
        sample_rate=sample_rate,
        voice_min_energy=voice_min_energy,

        # Voice Collection & Timing
        voice_collect_seconds=voice_collect_seconds,
        voice_max_collect_seconds=voice_max_collect_seconds,

        # Wake Word Detection
        wake_word=wake_word,
        wake_aliases=wake_aliases,
        wake_fuzzy_ratio=wake_fuzzy_ratio,
        stop_commands=_ensure_list(merged["stop_commands"]),
        stop_command_fuzzy_ratio=float(merged["stop_command_fuzzy_ratio"]),
        shush_detection_enabled=bool(merged["shush_detection_enabled"]),
        shush_high_low_ratio=float(merged["shush_high_low_ratio"]),
        shush_energy_floor=float(merged["shush_energy_floor"]),
        shush_consecutive_frames=int(merged["shush_consecutive_frames"]),

        # Whisper Speech Recognition
        whisper_model=whisper_model,
        whisper_backend=whisper_backend,
        whisper_device=whisper_device,
        whisper_compute_type=whisper_compute_type,
        whisper_cpu_threads=whisper_cpu_threads,
        whisper_beam_size=whisper_beam_size,
        whisper_vad_filter=whisper_vad_filter,
        whisper_min_confidence=whisper_min_confidence,
        whisper_no_speech_threshold=whisper_no_speech_threshold,
        whisper_min_audio_duration=whisper_min_audio_duration,

        # Speech-to-Text Engine
        stt_engine=stt_engine,
        vosk_wyoming_host=vosk_wyoming_host,
        vosk_wyoming_port=vosk_wyoming_port,
        vosk_ha_url=vosk_ha_url,
        vosk_ha_entity=vosk_ha_entity,
        vosk_language=vosk_language,
        vosk_model=vosk_model,
        vosk_timeout_sec=vosk_timeout_sec,
        vosk_fallback_to_whisper=vosk_fallback_to_whisper,

        # Voice Activity Detection (VAD)
        vad_enabled=vad_enabled,
        vad_aggressiveness=vad_aggressiveness,
        vad_frame_ms=vad_frame_ms,
        vad_pre_roll_ms=vad_pre_roll_ms,
        endpoint_silence_ms=endpoint_silence_ms,
        max_utterance_ms=max_utterance_ms,
        tts_max_utterance_ms=tts_max_utterance_ms,

        # UI/UX Features
        tune_enabled=tune_enabled,
        voice_control_mode=voice_control_mode,
        push_to_talk_key=push_to_talk_key,
        push_to_talk_enabled=push_to_talk_enabled,
        push_to_talk_global_capture=push_to_talk_global_capture,
        push_to_talk_mode=push_to_talk_mode,
        hot_window_enabled=hot_window_enabled,
        hot_window_seconds=hot_window_seconds,

        # UI Theme
        ui_theme=ui_theme,
        ui_accent_color=ui_accent_color,
        ui_core_theme=ui_core_theme,
        core_theme=core_theme,
        ai_core_theme=ai_core_theme,
        jarvis_display_mode=jarvis_display_mode,
        display_mode=display_mode,
        hud_display_mode=hud_display_mode,
        small_jarvis_position=small_jarvis_position,
        small_position=small_position,
        small_jarvis_corner=small_jarvis_corner,
        core_style=ui_core_theme,
        energy_core=ui_core_theme,
        reactor_theme=ui_core_theme,
        ai_core_style=ui_core_theme,
        ui_core=ui_core_theme,
        ui_core_style=ui_core_theme,
        ui_energy_core=ui_core_theme,
        core=ui_core_theme,
        style=ui_core_theme,
        low_power_mode=low_power_mode,
        echo_energy_threshold=echo_energy_threshold,
        echo_tolerance=echo_tolerance,
        # Fast tier (voice intent, tool routing, quick classifications)
        fast_model=fast_model,
        intent_judge_timeout_sec=intent_judge_timeout_sec,
        intent_judge_thinking_enabled=bool(merged["intent_judge_thinking_enabled"]),
        embeddings_enabled=embeddings_enabled,
        home_assistant_url=tts_home_assistant_url,
        home_assistant_token_file=tts_home_assistant_token_file,
        home_assistant_light_entity=str(
            merged.get("home_assistant_light_entity", "light.living_room")
        ).strip(),

        # Transcript Buffer
        transcript_buffer_duration_sec=transcript_buffer_duration_sec,

        # Memory & Dialogue
        dialogue_memory_timeout=dialogue_memory_timeout,
        memory_enrichment_max_results=memory_enrichment_max_results,
        memory_enrichment_source=memory_enrichment_source,
        tool_carryover_max_turns=tool_carryover_max_turns,
        tool_carryover_per_entry_chars=tool_carryover_per_entry_chars,
        memory_digest_enabled=memory_digest_enabled,
        tool_result_digest_enabled=tool_result_digest_enabled,
        agentic_max_turns=agentic_max_turns,
        tool_selection_strategy=tool_selection_strategy,
        tool_search_max_calls=tool_search_max_calls,
        planner_enabled=planner_enabled,
        planner_timeout_sec=planner_timeout_sec,
        intent_resolver_enabled=intent_resolver_enabled,
        intent_resolver_timeout_sec=intent_resolver_timeout_sec,
        intent_confidence_threshold=intent_confidence_threshold,

        # Location Services
        location_enabled=location_enabled,
        location_cache_minutes=location_cache_minutes,
        location_ip_address=location_ip_address,
        location_auto_detect=location_auto_detect,
        location_cgnat_resolve_public_ip=location_cgnat_resolve_public_ip,

        # Web Search
        web_search_enabled=web_search_enabled,
        brave_search_api_key=brave_search_api_key,
        wikipedia_fallback_enabled=wikipedia_fallback_enabled,
        background_tasks_enabled=background_tasks_enabled,
        skills_enabled=skills_enabled,
        skills_paths=skills_paths,
        document_search_enabled=document_search_enabled,
        document_search_paths=document_search_paths,

        # Dictation
        dictation_enabled=dictation_enabled,
        dictation_hotkey=dictation_hotkey,
        dictation_filler_removal=dictation_filler_removal,
        dictation_thinking_enabled=bool(merged["dictation_thinking_enabled"]),
        dictation_custom_dictionary=dictation_custom_dictionary,

        # MCP Integration
        mcps=mcps,
    )
