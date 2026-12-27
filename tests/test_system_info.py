"""Tests for detailed read-only system information and its routing."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from jarvis.listening.intent_router import route_deterministic
from jarvis.safety import SafetySession
from jarvis.tools.base import ToolContext
from jarvis.tools.types import ToolExecutionResult
from jarvis.tools.builtin import system_info
from jarvis.tools.builtin.system_info import (
    SystemInfoTool,
    _cpu_info,
    _gpu_info,
    _network_info,
    _read_apps_info,
    _read_disks_info,
    _services_info,
    clear_system_context_cache,
)


@pytest.fixture(autouse=True)
def _isolated_system_context():
    clear_system_context_cache()
    yield
    clear_system_context_cache()


def _ctx(language="de"):
    return ToolContext(
        None, None, "", "", "", 0, lambda _message: None, language=language
    )


def test_cpu_info_uses_model_name_and_filters_invalid_temperatures(
    monkeypatch,
):
    cpuinfo = """
processor : 0
model name : AMD Ryzen 5 2400G with Radeon Vega Graphics
cpu MHz : 3697.000
processor : 1
model name : AMD Ryzen 5 2400G with Radeon Vega Graphics
cpu MHz : 3697.000
"""
    monkeypatch.setattr(
        system_info,
        "_read_text",
        lambda path: cpuinfo if str(path).endswith("cpuinfo") else "",
    )
    monkeypatch.setattr(system_info.psutil, "cpu_count", lambda logical=True: 8 if logical else 4)
    monkeypatch.setattr(system_info.psutil, "cpu_percent", lambda interval=None: 0.0)
    monkeypatch.setattr(system_info.os, "getloadavg", lambda: (1.5, 2.5, 3.5))
    monkeypatch.setattr(
        system_info.psutil,
        "sensors_temperatures",
        lambda: {
            "amdgpu": [SimpleNamespace(current=73.0)],
            "k10temp": [SimpleNamespace(current=61.9)],
            "nct6795": [SimpleNamespace(current=127.0), SimpleNamespace(current=0.0)],
        },
    )

    data = _cpu_info()
    assert data["available"] is True
    assert data["model"].startswith("AMD Ryzen 5 2400G")
    assert data["logical_cores"] == 8
    assert data["physical_cores"] == 4
    assert data["frequency_mhz"] == 3697.0
    assert data["usage_percent"] == 0.0
    assert data["load_1"] == 1.5
    assert data["temperatures"] == {"amdgpu": 73.0, "k10temp": 61.9}


def test_gpu_info_parses_nvidia_smi(monkeypatch):
    monkeypatch.setattr(
        system_info.shutil, "which", lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None
    )
    monkeypatch.setattr(
        system_info,
        "_run_command",
        lambda argv, timeout_sec=2.0: subprocess.CompletedProcess(
            argv,
            0,
            "NVIDIA RTX 4070, 12288, 550.54.14\n",
            "",
        ),
    )

    data = _gpu_info()
    assert data["available"] is True
    assert data["gpus"][0]["name"] == "NVIDIA RTX 4070"
    assert data["gpus"][0]["vram_mb"] == 12288
    assert data["gpus"][0]["driver"] == "550.54.14"


def test_gpu_info_is_unavailable_without_hardware(monkeypatch):
    monkeypatch.setattr(system_info.shutil, "which", lambda name: None)
    monkeypatch.setattr(system_info, "_run_command", lambda *args, **kwargs: None)
    monkeypatch.setattr(system_info.Path, "glob", lambda self, pattern: iter(()))

    data = _gpu_info()
    assert data["available"] is False
    assert data["reason"]


def test_disks_info_reads_lsblk_size_and_mount_usage(monkeypatch):
    payload = {
        "blockdevices": [
            {
                "name": "sda",
                "size": 1000000,
                "type": "disk",
                "model": "Test Disk",
                "children": [
                    {
                        "name": "sda1",
                        "size": 400000,
                        "type": "part",
                        "fstype": "ext4",
                        "mountpoint": "/",
                    }
                ],
            }
        ]
    }
    monkeypatch.setattr(
        system_info.shutil, "which", lambda name: "/usr/bin/lsblk" if name == "lsblk" else None
    )
    monkeypatch.setattr(
        system_info,
        "_run_command",
        lambda argv, timeout_sec=2.0: subprocess.CompletedProcess(
            argv, 0, json.dumps(payload), ""
        ),
    )
    monkeypatch.setattr(
        system_info.psutil,
        "disk_usage",
        lambda mount: SimpleNamespace(
            total=400000, used=168000, free=232000, percent=42.0
        ),
    )

    data = _read_disks_info()
    assert data["available"] is True
    assert data["devices"][0]["size_bytes"] == 1000000
    assert data["devices"][1]["mountpoint"] == "/"
    assert data["devices"][1]["usage"]["percent"] == 42.0
    assert data["devices"][1]["usage"]["free_bytes"] == 232000


def test_network_info_reports_addresses_and_bounded_throughput(monkeypatch):
    addresses = {
        "lo": [
            SimpleNamespace(family=system_info.socket.AF_INET, address="127.0.0.1"),
            SimpleNamespace(family=system_info.socket.AF_INET6, address="::1"),
        ],
        "eth0": [
            SimpleNamespace(family=system_info.socket.AF_INET, address="192.168.1.5/24"),
            SimpleNamespace(family=system_info.socket.AF_INET6, address="fe80::1"),
        ],
    }
    first = {
        "lo": SimpleNamespace(bytes_recv=100, bytes_sent=50),
        "eth0": SimpleNamespace(bytes_recv=1000, bytes_sent=500),
    }
    second = {
        "lo": SimpleNamespace(bytes_recv=100, bytes_sent=50),
        "eth0": SimpleNamespace(bytes_recv=1500, bytes_sent=1000),
    }
    counter_calls = {"n": 0}

    def fake_counters(pernic=False):
        if not pernic:
            return SimpleNamespace(bytes_recv=2000, bytes_sent=3000)
        counter_calls["n"] += 1
        return first if counter_calls["n"] == 1 else second

    monkeypatch.setattr(system_info.psutil, "net_if_addrs", lambda: addresses)
    monkeypatch.setattr(system_info.psutil, "net_io_counters", fake_counters)
    monkeypatch.setattr(system_info.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(system_info.shutil, "which", lambda name: None)

    data = _network_info()
    assert data["available"] is True
    eth0 = next(interface for interface in data["interfaces"] if interface["name"] == "eth0")
    assert "192.168.1.5/24" in eth0["ipv4"]
    assert eth0["throughput"] == {"recv_mbps": 0.0025, "send_mbps": 0.0025}
    assert data["total_recv_bytes"] == 2000


def test_services_info_parses_running_units(monkeypatch):
    monkeypatch.setattr(
        system_info.shutil, "which", lambda name: "/usr/bin/systemctl" if name == "systemctl" else None
    )
    monkeypatch.setattr(
        system_info,
        "_run_command",
        lambda argv, timeout_sec=3.0: subprocess.CompletedProcess(
            argv,
            0,
            "ssh.service loaded active running OpenSSH Server\n"
            "systemd-logind.service loaded active running Logind\n",
            "",
        ),
    )

    data = _services_info()
    assert data["available"] is True
    assert data["running_count"] == 2
    assert data["units"][:2] == ["ssh.service", "systemd-logind.service"]


def test_apps_info_prefers_localized_names(monkeypatch, tmp_path):
    (tmp_path / "foo.desktop").write_text(
        "[Desktop Entry]\nName=Plain Name\nName[de]=Test-App\nName[en]=Test App\n",
        encoding="utf-8",
    )
    (tmp_path / "bar.desktop").write_text(
        "[Desktop Entry]\nName=Plain Bar\nName[en]=English Bar\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(system_info, "_APPLICATION_DIRS", [tmp_path])

    data = _read_apps_info()
    assert data["available"] is True
    assert data["count"] == 2
    assert "Test-App" in data["applications"]
    assert "English Bar" in data["applications"]


def test_system_info_reports_unavailable_without_hallucinating(monkeypatch):
    monkeypatch.setitem(
        system_info._READERS,
        "gpu",
        lambda: {"available": False, "reason": "Keine Grafikkarte gefunden"},
    )
    tool = SystemInfoTool()
    result = tool.run({"metric": "gpu"}, _ctx("de"))
    assert result.success is True
    assert "Keine Grafikkarte gefunden" in (result.reply_text or "")
    assert result.result_metadata["unavailable"] is True


def test_system_info_all_combines_sections(monkeypatch):
    monkeypatch.setattr(
        system_info,
        "_READERS",
        {
            "cpu": lambda: {
                "available": True,
                "model": "Test CPU",
                "logical_cores": 4,
                "physical_cores": 2,
                "usage_percent": 10.0,
            },
            "gpu": lambda: {
                "available": True,
                "gpus": [{"name": "Test GPU", "vram_mb": 1024, "driver": None}],
            },
            "system": lambda: {
                "available": True,
                "distribution": "Test OS",
                "kernel": "6.0",
                "architecture": "x86_64",
                "desktop": "KDE Plasma",
                "uptime_seconds": 6123,
                "battery": None,
            },
        },
    )
    result = SystemInfoTool().run({"metric": "all"}, _ctx("de"))
    assert result.success is True
    reply = result.reply_text or ""
    assert "Test CPU" in reply
    assert "Test GPU" in reply
    assert "Test OS" in reply
    assert "Uptime:" in reply


@pytest.mark.parametrize("text,metric", [
    ("Welche Grafikkarte habe ich?", "gpu"),
    ("Wie schnell ist mein CPU-Takt?", "cpu"),
    ("Wie lange läuft der Rechner?", "system"),
    ("Wie voll ist der Akku?", "system"),
    ("Welches Betriebssystem läuft?", "system"),
    ("Welche Dienste laufen?", "services"),
    ("Welche Programme sind installiert?", "apps"),
    ("Wie sind meine Datenträger?", "disks"),
    ("Wie ist mein Netzwerk / IP?", "network"),
    ("Systeminfo", "all"),
])
def test_deterministic_router_routes_system_info(text, metric):
    route = route_deterministic(text)
    assert route is not None
    assert route.tool == "getSystemInfo"
    assert route.args == {"metric": metric}


def test_registry_exposes_and_executes_system_info():
    from jarvis.safety import SafetySession
    from jarvis.tools.registry import BUILTIN_TOOLS, run_tool_with_retries

    assert "getSystemInfo" in BUILTIN_TOOLS
    cfg = SimpleNamespace(mcps={}, voice_debug=False, skills_enabled=False)
    result = run_tool_with_retries(
        db=None,
        cfg=cfg,
        tool_name="getSystemInfo",
        tool_args={"metric": "cpu"},
        system_prompt="",
        original_prompt="",
        redacted_text="",
        max_retries=0,
        safety_session=SafetySession(),
    )
    assert result.success is True
    assert "Modell:" in (result.reply_text or "")


def test_system_info_rejects_unknown_metric():
    from jarvis.tools.registry import run_tool_with_retries

    cfg = SimpleNamespace(mcps={}, voice_debug=False, skills_enabled=False)
    result = run_tool_with_retries(
        db=None,
        cfg=cfg,
        tool_name="getSystemInfo",
        tool_args={"metric": "watermark"},
        system_prompt="",
        original_prompt="",
        redacted_text="",
        max_retries=0,
        safety_session=SafetySession(),
    )
    assert result.success is False
    assert "Unbekannte Systeminformation" in (result.error_message or "")


def test_engine_routes_system_info_without_model(monkeypatch, mock_config, db, dialogue_memory):
    from jarvis.reply import engine

    calls = []

    def fake_run(**kwargs):
        calls.append(kwargs)
        return ToolExecutionResult(True, "Test GPU answer")

    monkeypatch.setattr("jarvis.tools.registry.run_tool_with_retries", fake_run)
    reply = engine.run_reply_engine(
        db=db,
        cfg=mock_config,
        tts=None,
        text="Welche Grafikkarte habe ich?",
        dialogue_memory=dialogue_memory,
        language="de",
        quiet=True,
    )
    assert reply == "Test GPU answer"
    assert calls and calls[0]["tool_name"] == "getSystemInfo"
    assert calls[0]["tool_args"] == {"metric": "gpu"}
    assert isinstance(calls[0].get("safety_session"), SafetySession)


def test_existing_processes_route_still_wins():
    route = route_deterministic("Welche Programme laufen?")
    assert route is not None
    assert route.tool == "getSystemStats"
    assert route.args == {"metric": "processes"}