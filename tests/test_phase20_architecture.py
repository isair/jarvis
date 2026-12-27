"""Phase 20 architecture: one chat LLM, deterministic routing, Pico TTS.

These tests assert the boundaries that must hold without live services:
LM Studio is the only chat provider/model, simple commands never call the
LLM, and the local tools/Home Assistant light path work without a model.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from jarvis.config import (
    DEFAULT_CHAT_MODEL,
    SUPPORTED_CHAT_MODELS,
    get_default_config,
    load_settings,
)
from jarvis.llm import Tier, resolve_model
from jarvis.listening.intent_router import (
    DeterministicIntentJudge,
    route_deterministic,
)
from jarvis.tools.builtin.system_tools import (
    LaunchAppTool,
    SetLightTool,
    SystemStatsTool,
)
from jarvis.tools.base import ToolContext
from jarvis.tools.types import ToolExecutionResult


def _ctx(language="de", cfg=None):
    return ToolContext(
        db=None,
        cfg=cfg,
        system_prompt="",
        original_prompt="",
        redacted_text="",
        max_retries=0,
        user_print=lambda _msg: None,
        language=language,
    )


def test_single_chat_model_and_lm_studio_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_CONFIG_PATH", str(tmp_path / "config.json"))
    settings = load_settings()

    assert settings.llm_provider == "openai_compatible"
    assert settings.llm_base_url == "http://127.0.0.1:1234/v1"
    assert settings.llm_chat_model == DEFAULT_CHAT_MODEL
    assert settings.llm_chat_model == "qwen2.5-coder-0.5b-instruct"
    # No fast/intent/router model: every tier resolves to the one chat model.
    assert settings.fast_model == settings.llm_chat_model
    assert resolve_model(settings, Tier.FAST) == settings.llm_chat_model
    assert resolve_model(settings, Tier.CHAT) == settings.llm_chat_model
    # Embeddings are opt-in and not loaded by default.
    assert settings.embeddings_enabled is False
    assert settings.embedding_model == ""
    # Pico TTS is the default; no local TTS model is loaded.
    assert settings.tts_engine == "home_assistant"
    # No retired intent/fast model IDs are offered.
    assert "qwen3.5:0.8b" not in SUPPORTED_CHAT_MODELS
    assert "qwen3.8:27b" not in SUPPORTED_CHAT_MODELS
    assert len(SUPPORTED_CHAT_MODELS) == 1


@pytest.mark.parametrize("text,tool,args", [
    ("Wie viel RAM ist belegt?", "getSystemStats", {"metric": "ram"}),
    ("Wie viel CPU wird verwendet?", "getSystemStats", {"metric": "cpu"}),
    ("Wie warm ist mein PC?", "getSystemStats", {"metric": "temperature"}),
    ("Wie viel Platz ist frei?", "getSystemStats", {"metric": "disk"}),
    ("Welche Programme laufen?", "getSystemStats", {"metric": "processes"}),
    ("Wie spät ist es?", "getTime", {}),
    ("Wie spät ist es in Berlin?", "getTime", {"location": "Berlin"}),
    ("Öffne Firefox", "launchApp", {"app": "firefox"}),
    ("Mach das Licht an", "setLight", {"action": "on"}),
    ("Mach das Licht aus", "setLight", {"action": "off"}),
    ("Lauter", "setVolume", {"action": "up"}),
    ("Leiser", "setVolume", {"action": "down"}),
    ("Setze Lautstärke auf 40%", "setVolume", {"action": "set", "percent": 40}),
])
def test_deterministic_router_examples(text, tool, args):
    route = route_deterministic(text)
    assert route is not None
    assert route.tool == tool
    assert route.args == args


def test_deterministic_router_extracts_weather_place():
    route = route_deterministic("Wie ist das Wetter in Berlin?")
    assert route is not None and route.tool == "getWeather"
    assert route.args["location"] == "Berlin"


def test_deterministic_router_identity_answers():
    assert route_deterministic("Wie ist dein Name?").reply == "Ich bin Jarvis."
    assert route_deterministic("Who are you?").reply == "I'm Jarvis."
    capabilities = route_deterministic("Was kannst du?")
    assert capabilities is not None and "Systemwerte" in capabilities.reply


def test_deterministic_router_leaves_unknown_chat_to_the_model():
    assert route_deterministic("Erkläre mir die Quantenmechanik") is None


def test_deterministic_intent_judge_is_directed_for_commands():
    judge = DeterministicIntentJudge(SimpleNamespace(wake_word="jarvis", wake_aliases=[]))
    verdict = judge.judge([], current_text="Wie viel RAM ist belegt?")
    assert verdict is not None and verdict.directed is True
    ambient = judge.judge([], current_text="Irgendwas in der Wohnung")
    assert ambient is not None and ambient.directed is False


def test_system_stats_tool_returns_real_values():
    tool = SystemStatsTool()
    result = tool.run({"metric": "ram"}, _ctx("de"))
    assert result.success is True
    assert "RAM" in result.reply_text
    assert "%" in result.reply_text

    cpu = tool.run({"metric": "cpu"}, _ctx("en"))
    assert cpu.success is True
    assert "CPU" in cpu.reply_text


def test_launch_app_rejects_unknown_and_arbitrary_apps():
    tool = LaunchAppTool()
    denied = tool.run({"app": "rm -rf /"}, _ctx("de"))
    assert denied.success is False
    assert "nicht" in denied.error_message.lower() or "erlaubt" in denied.error_message.lower()

    missing = tool.run({"app": "definitely-not-installed-xyz"}, _ctx("de"))
    assert missing.success is False


def test_set_light_uses_home_assistant_and_reports_auth_errors(tmp_path):
    token = tmp_path / "ha_token"
    token.write_text("test-token", encoding="utf-8")
    cfg = SimpleNamespace(
        home_assistant_url="http://ha.test:8123",
        home_assistant_token_file=str(token),
        home_assistant_light_entity="light.buero",
    )
    tool = SetLightTool()

    response = MagicMock(status_code=200)
    with patch("requests.post", return_value=response) as post:
        result = tool.run({"action": "on"}, _ctx("de", cfg))
    assert result.success is True
    assert "Licht" in result.reply_text
    assert post.call_args.args[0].endswith("/api/services/light/turn_on")
    assert post.call_args.kwargs["json"] == {"entity_id": "light.buero"}

    unauthorized = MagicMock(status_code=401)
    with patch("requests.post", return_value=unauthorized):
        failed = tool.run({"action": "on"}, _ctx("de", cfg))
    assert failed.success is False
    assert "token" in failed.error_message.lower()


def test_reply_engine_uses_deterministic_tool_without_llm(monkeypatch):
    from jarvis.reply import engine as engine_module

    calls = []

    def fake_tool(**kwargs):
        calls.append(kwargs)
        return ToolExecutionResult(success=True, reply_text="RAM: 42,0% belegt.")

    def forbidden_llm(*args, **kwargs):
        raise AssertionError("LM Studio must not be called for a deterministic command")

    monkeypatch.setattr("jarvis.tools.registry.run_tool_with_retries", fake_tool)
    monkeypatch.setattr(engine_module, "chat_with_messages", forbidden_llm)

    reply = engine_module.run_reply_engine(
        db=None,
        cfg=SimpleNamespace(),
        tts=None,
        text="Wie viel RAM ist belegt?",
        dialogue_memory=None,
        language="de",
    )
    assert reply == "RAM: 42,0% belegt."
    assert len(calls) == 1
    assert calls[0]["tool_name"] == "getSystemStats"
    assert calls[0]["tool_args"] == {"metric": "ram"}


def test_tts_default_is_home_assistant_and_missing_token_fails():
    from jarvis.output.tts import HomeAssistantTTS, create_tts_engine

    engine = create_tts_engine(engine="home_assistant", enabled=True)
    assert isinstance(engine, HomeAssistantTTS)

    missing = HomeAssistantTTS(enabled=True, token_file="/nonexistent/ha_token")
    request = MagicMock()
    request.text = "hallo"
    request.abandoned = False
    request.duration_callback = None
    request._interrupt_callback = None
    request.cancellation_event = None
    assert missing._speak_once(request) is False
    assert missing.get_last_spoken_text() != "hallo"

def test_llm_tool_selection_strategy_is_disabled(monkeypatch):
    from jarvis.tools import selection as selection_module
    from jarvis.tools.registry import BUILTIN_TOOLS
    from jarvis.tools.selection import ToolSelectionStrategy, select_tools

    def forbidden(*args, **kwargs):
        raise AssertionError("LLM tool selection must not run")

    monkeypatch.setattr(selection_module, "_select_llm", forbidden)
    selected = select_tools(
        "Wie viel RAM ist belegt?",
        BUILTIN_TOOLS,
        {},
        strategy=ToolSelectionStrategy.LLM,
        llm_backend=MagicMock(),
        llm_model="qwen2.5-coder-0.5b-instruct",
    )
    assert "getSystemStats" in selected


def test_intent_judge_has_no_chat_model_fallback():
    from jarvis.listening.intent_judge import IntentJudge, IntentJudgeConfig
    from jarvis.listening.transcript_buffer import TranscriptSegment

    calls = []

    class Backend:
        def chat(self, *args, **kwargs):
            calls.append(args)
            return None

    cfg = SimpleNamespace(
        llm_provider="openai_compatible",
        llm_base_url="http://127.0.0.1:1234/v1",
        llm_chat_model="qwen2.5-coder-0.5b-instruct",
        fast_model="qwen2.5-coder-0.5b-instruct",
    )
    judge = IntentJudge(IntentJudgeConfig(cfg=cfg, model="qwen2.5-coder-0.5b-instruct"))
    with patch("jarvis.listening.intent_judge.get_llm_backend", return_value=Backend()):
        verdict = judge.judge([TranscriptSegment("Jarvis, was ist los?", 1.0, 2.0)])
    assert verdict is None
    assert len(calls) == 1  # no second-model fallback


def test_listener_uses_deterministic_intent_judge():
    from jarvis.listening.intent_router import DeterministicIntentJudge
    from jarvis.listening.listener import create_intent_judge

    judge = create_intent_judge(SimpleNamespace(wake_word="jarvis", wake_aliases=[]))
    assert isinstance(judge, DeterministicIntentJudge)

def test_set_volume_get_set_and_missing_backend(monkeypatch):
    import subprocess
    from jarvis.tools.builtin.system_tools import SetVolumeTool

    tool = SetVolumeTool()
    monkeypatch.setattr(
        "jarvis.tools.builtin.system_tools.shutil.which",
        lambda name: "/usr/bin/pactl" if name == "pactl" else None,
    )

    def fake_run(args, **kwargs):
        if args[:2] == ["pactl", "get-sink-volume"]:
            return subprocess.CompletedProcess(args, 0, stdout="Volume: 35%\n", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(tool, "_run_cli", fake_run)
    assert tool.run({"action": "get"}, _ctx("de")).reply_text == "Lautstärke: 35%."
    assert tool.run({"action": "set", "percent": 60}, _ctx("de")).reply_text == "Lautstärke auf 60% gesetzt."

    monkeypatch.setattr(
        "jarvis.tools.builtin.system_tools.shutil.which",
        lambda name: None,
    )
    missing = tool.run({"action": "get"}, _ctx("de"))
    assert missing.success is False
    assert "Lautstärkesteuerung" in missing.error_message

@pytest.mark.parametrize("text", [
    "Wer bist du?",
    "Wie heißt du?",
    "Wie ist dein Name?",
    "Bist du Jarvis?",
])
def test_identity_fast_path_always_says_jarvis(text):
    route = route_deterministic(text)
    assert route is not None
    assert route.tool is None
    assert route.reply == "Ich bin Jarvis."


@pytest.mark.parametrize("text", [
    "wenn du", "wenn", "und", "denk mal", "", "was", "wie",
])
def test_incomplete_input_is_detected(text):
    from jarvis.listening.intent_router import is_incomplete_input
    assert is_incomplete_input(text) is True


@pytest.mark.parametrize("text", [
    "RAM", "CPU", "Uhr", "Wetter", "Wie spät ist es?",
    "Wer bist du?", "Wie ist dein Name?", "ja", "nein", "danke",
])
def test_complete_short_input_is_not_incomplete(text):
    from jarvis.listening.intent_router import is_incomplete_input
    assert is_incomplete_input(text) is False


def test_reply_only_explanations_skip_tools_and_planner():
    from jarvis.reply import engine as engine_module

    def forbidden(*args, **kwargs):
        raise AssertionError("reply-only request must not select tools/plan/memory")

    with patch.object(engine_module, "select_tools", side_effect=forbidden), \
         patch.object(engine_module, "plan_query", side_effect=forbidden), \
         patch.object(engine_module, "extract_search_params_for_memory", side_effect=forbidden), \
         patch.object(engine_module, "chat_with_messages", return_value={"message": {"content": "Erklärung."}}):
        reply = engine_module.run_reply_engine(
            db=None,
            cfg=SimpleNamespace(**get_default_config()),
            tts=None,
            text="Erkläre mir die Quantenmechanik",
            dialogue_memory=None,
            language="de",
        )
    assert reply == "Erklärung."


def test_incomplete_input_gets_clarification_without_llm_or_tools():
    from jarvis.reply import engine as engine_module

    def forbidden(*args, **kwargs):
        raise AssertionError("incomplete input must not call the LLM, tools or planner")

    with patch.object(engine_module, "select_tools", side_effect=forbidden), \
         patch.object(engine_module, "plan_query", side_effect=forbidden), \
         patch.object(engine_module, "extract_search_params_for_memory", side_effect=forbidden), \
         patch.object(engine_module, "chat_with_messages", side_effect=forbidden):
        reply = engine_module.run_reply_engine(
            db=None,
            cfg=SimpleNamespace(),
            tts=None,
            text="wenn du",
            dialogue_memory=None,
            language="de",
        )
    assert "präzisieren" in reply or "clarify" in reply


def test_greeting_bypasses_planner_memory_and_llm():
    from jarvis.reply import engine as engine_module

    def forbidden(*args, **kwargs):
        raise AssertionError("greeting must not call tools, planner, memory or the LLM")

    with patch.object(engine_module, "select_tools", side_effect=forbidden), \
         patch.object(engine_module, "plan_query", side_effect=forbidden), \
         patch.object(engine_module, "extract_search_params_for_memory", side_effect=forbidden), \
         patch.object(engine_module, "chat_with_messages", side_effect=forbidden):
        reply = engine_module.run_reply_engine(
            db=None,
            cfg=SimpleNamespace(),
            tts=None,
            text="Hallo",
            dialogue_memory=None,
            language="de",
        )
    assert "Hallo" in reply


def test_single_word_system_metric_routes_without_llm(monkeypatch):
    from jarvis.reply import engine as engine_module

    calls = []

    def fake_tool(**kwargs):
        calls.append(kwargs)
        return ToolExecutionResult(success=True, reply_text="RAM: 42,0% belegt.")

    def forbidden_llm(*args, **kwargs):
        raise AssertionError("system metric must not call LM Studio")

    monkeypatch.setattr("jarvis.tools.registry.run_tool_with_retries", fake_tool)
    monkeypatch.setattr(engine_module, "chat_with_messages", forbidden_llm)

    reply = engine_module.run_reply_engine(
        db=None,
        cfg=SimpleNamespace(),
        tts=None,
        text="RAM",
        dialogue_memory=None,
        language="de",
    )
    assert reply == "RAM: 42,0% belegt."
    assert len(calls) == 1
    assert calls[0]["tool_name"] == "getSystemStats"
    assert calls[0]["tool_args"] == {"metric": "ram"}

def _fake_disk_usage(total, used, free, percent):
    # Deliberately no mount_point: the old code read that attribute and failed.
    return SimpleNamespace(total=total, used=used, free=free, percent=percent)


def test_disk_tool_uses_real_mountpoints_and_dedupes(monkeypatch):
    import psutil
    from jarvis.tools.builtin.system_tools import SystemStatsTool

    partitions = [
        SimpleNamespace(device="/dev/sda1", mountpoint="/", fstype="ext4"),
        SimpleNamespace(device="/dev/sda1", mountpoint="/", fstype="ext4"),
        SimpleNamespace(device="/dev/sda1", mountpoint="/boot", fstype="ext4"),
        SimpleNamespace(device="/dev/sda2", mountpoint="/home", fstype="ext4"),
        SimpleNamespace(device="/dev/sda3", mountpoint="/tmp", fstype="tmpfs"),
        SimpleNamespace(device="/dev/zram0", mountpoint="/dev/zram0", fstype="zram"),
    ]
    usages = {
        "/": _fake_disk_usage(100 * 1024**3, 40 * 1024**3, 60 * 1024**3, 40.0),
        "/boot": _fake_disk_usage(10 * 1024**3, 2 * 1024**3, 8 * 1024**3, 20.0),
        "/home": _fake_disk_usage(50 * 1024**3, 10 * 1024**3, 40 * 1024**3, 20.0),
    }
    monkeypatch.setattr(psutil, "disk_partitions", lambda all=False: partitions)
    monkeypatch.setattr(psutil, "disk_usage", lambda mount: usages[mount])

    result = SystemStatsTool().run({"metric": "disk"}, _ctx("de"))
    assert result.success is True
    assert "auf /:" in result.reply_text
    assert "40,0%" in result.reply_text
    assert "40,0 von 100,0 GB belegt" in result.reply_text
    assert "60,0 GB frei" in result.reply_text
    assert "mount_point" not in result.reply_text


def test_disk_tool_falls_back_when_root_is_inaccessible(monkeypatch):
    import psutil
    from jarvis.tools.builtin.system_tools import SystemStatsTool

    partitions = [
        SimpleNamespace(device="/dev/sda1", mountpoint="/", fstype="ext4"),
        SimpleNamespace(device="/dev/sda1", mountpoint="/boot", fstype="ext4"),
    ]

    def fake_usage(mount):
        if mount == "/":
            raise PermissionError("permission denied")
        return _fake_disk_usage(10_000_000_000, 2_000_000_000, 8_000_000_000, 20.0)

    monkeypatch.setattr(psutil, "disk_partitions", lambda all=False: partitions)
    monkeypatch.setattr(psutil, "disk_usage", fake_usage)

    result = SystemStatsTool().run({"metric": "disk"}, _ctx("de"))
    assert result.success is True
    assert "auf /boot:" in result.reply_text


def test_disk_tool_reports_error_when_no_mount_is_readable(monkeypatch):
    import psutil
    from jarvis.tools.builtin.system_tools import SystemStatsTool

    monkeypatch.setattr(
        psutil, "disk_partitions",
        lambda all=False: [SimpleNamespace(device="/dev/sda1", mountpoint="/", fstype="ext4")],
    )

    def fake_usage(_mount):
        raise PermissionError("permission denied")

    monkeypatch.setattr(psutil, "disk_usage", fake_usage)
    result = SystemStatsTool().run({"metric": "disk"}, _ctx("de"))
    assert result.success is False
    assert "nicht verfügbar" in result.error_message

def test_chat_payload_uses_text_protocol_for_small_models():
    from jarvis.reply import engine as engine_module

    schema = [{"type": "function", "function": {"name": "getTime", "parameters": {}}}]
    tools, extra = engine_module._chat_tool_payload(
        True, schema, {"getTime": {"type": "object"}}, 4,
    )
    assert tools is None
    assert extra is None


def test_chat_payload_keeps_native_protocol_for_large_models():
    from jarvis.reply import engine as engine_module

    schema = [{"type": "function", "function": {"name": "getTime", "parameters": {}}}]
    tools, extra = engine_module._chat_tool_payload(
        False, schema, {"getTime": {"type": "object"}}, 4,
    )
    assert tools == schema
    assert extra is not None and "response_schema" in extra

def test_persona_stays_jarvis_when_wake_word_is_changed():
    from jarvis.reply import engine as engine_module

    cfg = SimpleNamespace(**get_default_config())
    cfg.wake_word = "hallo"
    captured = []

    def fake_chat(**kwargs):
        captured.extend(kwargs.get("messages") or [])
        return {"message": {"content": "Antwort."}}

    with patch.object(engine_module, "chat_with_messages", side_effect=fake_chat), \
         patch.object(engine_module, "plan_query", return_value=["Reply to the user."]), \
         patch.object(engine_module, "select_tools", return_value=[]), \
         patch.object(engine_module, "extract_search_params_for_memory",
                      return_value={"keywords": []}):
        reply = engine_module.run_reply_engine(
            db=None,
            cfg=cfg,
            tts=None,
            text="Erkläre mir die Quantenmechanik",
            dialogue_memory=None,
            language="de",
        )
    assert reply == "Antwort."
    system_messages = [m.get("content", "") for m in captured if m.get("role") == "system"]
    assert any("named Jarvis" in content for content in system_messages)
    assert not any("named Hallo" in content for content in system_messages)


def test_identity_with_custom_wake_word_says_jarvis():
    from jarvis.reply import engine as engine_module

    cfg = SimpleNamespace(**get_default_config())
    cfg.wake_word = "hallo"
    reply = engine_module.run_reply_engine(
        db=None,
        cfg=cfg,
        tts=None,
        text="Wie heißt du?",
        dialogue_memory=None,
        language="de",
    )
    assert reply == "Ich bin Jarvis."

def test_system_stats_all_includes_ram_cpu_and_disk(monkeypatch):
    import psutil
    from jarvis.tools.builtin.system_tools import SystemStatsTool

    # Keep the disk portion deterministic while still exercising the real
    # RAM/CPU reads on this machine.
    monkeypatch.setattr(
        psutil, "disk_partitions",
        lambda all=False: [SimpleNamespace(
            device="/dev/sda1", mountpoint="/", fstype="ext4",
        )],
    )
    monkeypatch.setattr(
        psutil, "disk_usage",
        lambda mount: _fake_disk_usage(
            100 * 1024**3, 40 * 1024**3, 60 * 1024**3, 40.0,
        ),
    )

    result = SystemStatsTool().run({"metric": "all"}, _ctx("de"))
    assert result.success is True
    assert "RAM" in result.reply_text
    assert "CPU" in result.reply_text
    assert "Platten auf /:" in result.reply_text
    assert "40,0%" in result.reply_text

def test_startup_does_not_claim_a_model_warmup(capsys):
    import inspect

    from jarvis.listening import listener as listener_mod

    source = inspect.getsource(listener_mod.VoiceListener._run)
    assert "Warming up models" not in source
    listener_mod.VoiceListener._report_llm_warmup(listener_mod.VoiceListener.__new__(listener_mod.VoiceListener))
    captured = capsys.readouterr().out
    assert "LLM warmup disabled" in captured
    assert "Warming up models" not in captured
