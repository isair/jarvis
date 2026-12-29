"""Read-only local system detail tools.

The tool exposes CPU, GPU, storage, network, OS/uptime/battery, systemd and
application information that the built-in compact statistics tool does not
cover.  All readers are local and bounded.  Missing capabilities are reported
as unavailable; no value is invented.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import psutil

from ...debug import debug_log
from ..base import Tool, ToolContext
from ..types import ToolExecutionResult


_CONTEXT_LOCK = threading.Lock()
_CONTEXT: dict[str, tuple[float, dict[str, Any]]] = {}
_CONTEXT_TTL_SEC = 5.0

_APPLICATION_DIRS = [
    Path("/usr/share/applications"),
    Path(os.path.expanduser("~/.local/share/applications")),
]

_VENDOR_NAMES = {
    "0x8086": "Intel",
    "0x1002": "AMD",
    "0x10de": "NVIDIA",
    "0x1af4": "Red Hat Virtio",
    "0x15ad": "VMware",
    "0x1234": "QEMU",
}


def _language(context: ToolContext) -> str:
    return "en" if str(getattr(context, "language", "") or "").lower().startswith("en") else "de"


def _num(value: Optional[float], digits: int = 1) -> str:
    if value is None:
        return "?"
    return f"{value:.{digits}f}".replace(".", ",")


def _run_command(argv: list[str], timeout_sec: float = 2.0) -> Optional[subprocess.CompletedProcess]:
    try:
        return subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        debug_log(f"system info command failed: {argv[0]}: {exc}", "tools")
        return None


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _human_bytes(num_bytes: Optional[int]) -> str:
    if num_bytes is None:
        return "?"
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024.0 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:.1f} TB"


def _parse_version(output: str) -> Optional[str]:
    match = re.search(r"(\d+(?:\.\d+)+(?:[.-][0-9]+)?)", output or "")
    return match.group(1) if match else None


def _command_version(argv: list[str]) -> Optional[str]:
    if not shutil.which(argv[0]):
        return None
    result = _run_command(argv, timeout_sec=2.0)
    if result is None or result.returncode != 0:
        return None
    text = (result.stdout or "") + "\n" + (result.stderr or "")
    return _parse_version(text)


def _cpu_info() -> dict[str, Any]:
    model: Optional[str] = None
    frequencies: list[float] = []
    try:
        cpuinfo = _read_text(Path("/proc/cpuinfo"))
    except Exception:
        cpuinfo = ""
    for line in cpuinfo.splitlines():
        key, _, value = line.partition(":")
        key = key.strip().lower()
        if key in {"model name", "hardware", "cpu model"} and model is None:
            value = value.strip()
            if value:
                model = value
        elif key == "processor" and model is None:
            # On ARM this is the CPU model; on x86 it is the core index.
            candidate = value.strip()
            if candidate and not candidate.isdigit():
                model = candidate
        elif key == "cpu mhz":
            try:
                frequencies.append(float(value.strip()))
            except ValueError:
                pass
    if not model:
        model = platform.processor() or "unbekannt"

    usage = psutil.cpu_percent(interval=0.1)
    try:
        load_1, load_5, load_15 = os.getloadavg()
    except OSError:
        load_1 = load_5 = load_15 = None

    temperatures: dict[str, float] = {}
    try:
        sensors = psutil.sensors_temperatures() or {}
        for name, entries in sensors.items():
            for entry in entries:
                current = getattr(entry, "current", None)
                # Some kernels expose sentinel/invalid sensor values such as
                # 127 °C or 0 °C.  Do not present those as real temperatures.
                if current is not None and 0.0 < float(current) <= 120.0:
                    temperatures[str(name)] = float(current)
                    break
    except (AttributeError, NotImplementedError, OSError):
        pass

    return {
        "available": True,
        "model": model,
        "logical_cores": psutil.cpu_count(logical=True) or os.cpu_count() or 1,
        "physical_cores": psutil.cpu_count(logical=False),
        "frequency_mhz": round(max(frequencies), 0) if frequencies else None,
        "usage_percent": usage,
        "load_1": load_1,
        "load_5": load_5,
        "load_15": load_15,
        "temperatures": temperatures,
    }


def _gpu_info() -> dict[str, Any]:
    gpus: list[dict[str, Any]] = []

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        result = _run_command(
            [nvidia_smi, "--query-gpu=name,memory.total,driver_version,utilization.gpu",
             "--format=csv,noheader,nounits"],
            timeout_sec=2.0,
        )
        if result is not None and result.returncode == 0:
            for line in (result.stdout or "").splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) < 2:
                    continue
                try:
                    vram_mb = int(float(parts[1]))
                except ValueError:
                    vram_mb = None
                load_percent = None
                if len(parts) > 3:
                    try:
                        load_percent = int(float(parts[3]))
                    except ValueError:
                        load_percent = None
                gpus.append({
                    "name": parts[0],
                    "vram_mb": vram_mb,
                    "driver": parts[2] if len(parts) > 2 else None,
                    "source": "nvidia-smi",
                    "load_percent": load_percent,
                })

    if not gpus:
        lspci = shutil.which("lspci")
        if lspci:
            result = _run_command([lspci, "-nn"], timeout_sec=2.0)
            if result is not None and result.returncode == 0:
                for line in (result.stdout or "").splitlines():
                    if not re.search(r"\b(vga|3d|display)\b", line, re.IGNORECASE):
                        continue
                    name = line.split(": ", 1)[1] if ": " in line else line
                    gpus.append({"name": name, "vram_mb": None, "driver": None, "source": "lspci", "load_percent": None})

    if not gpus:
        for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
            if not re.fullmatch(r"card\d+", card.name):
                continue
            device = card / "device"
            vendor_id = _read_text(device / "vendor").strip() or None
            name = _read_text(device / "product_name").strip()
            if not name:
                uevent = _read_text(device / "uevent")
                match = re.search(r"([^=\n]+)=", uevent)
                name = match.group(1) if match else card.name
            if name:
                gpus.append({
                    "name": name,
                    "vram_mb": None,
                    "driver": _read_text(device / "driver").strip() or None,
                    "vendor_id": vendor_id,
                    "source": "sysfs",
                    "load_percent": None,
                })

    if not gpus:
        return {
            "available": False,
            "reason": "Keine Grafikkarte oder keine GPU-Daten verfügbar.",
        }
    # Read GPU utilisation from sysfs where the kernel exposes it (AMD/Intel).
    # nvidia-smi would need a separate --query; keep the sysfs fallback simple.
    for gpu in gpus:
        vendor_id = str(gpu.get("vendor_id") or "")
        gpu["vendor"] = _VENDOR_NAMES.get(vendor_id.lower())
        if "load_percent" not in gpu:
            gpu["load_percent"] = None
    # Try to match sysfs gpu_busy_percent to detected GPUs.
    try:
        for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
            if not re.fullmatch(r"card\d+", card.name):
                continue
            busy_file = card / "device" / "gpu_busy_percent"
            if not busy_file.is_file():
                continue
            try:
                value = int(_read_text(busy_file).strip())
            except (ValueError, OSError):
                continue
            # Assign to the first GPU without a load value.
            for gpu in gpus:
                if gpu.get("load_percent") is None:
                    gpu["load_percent"] = value
                    break
    except Exception:
        pass
    return {"available": True, "gpus": gpus[:4]}


def _flatten_devices(nodes: list[dict[str, Any]], depth: int = 0) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        result.append({**node, "_depth": depth})
        result.extend(_flatten_devices(node.get("children") or [], depth + 1))
    return result


def _read_disks_info() -> dict[str, Any]:
    lsblk = shutil.which("lsblk")
    if lsblk:
        result = _run_command(
            [lsblk, "-b", "-J", "-o", "NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT,MODEL"],
            timeout_sec=2.0,
        )
        if result is not None and result.returncode == 0:
            try:
                data = json.loads(result.stdout or "{}")
            except json.JSONDecodeError:
                data = {}
            devices = _flatten_devices(data.get("blockdevices") or [])
            if devices:
                for device in devices:
                    if device.get("size_bytes") is None:
                        try:
                            device["size_bytes"] = int(device.get("size"))
                        except (TypeError, ValueError):
                            device["size_bytes"] = None
                    mounts = device.get("mountpoints")
                    if isinstance(mounts, list):
                        mount = next((item for item in mounts if item), None)
                    else:
                        mount = device.get("mountpoint")
                    usage = None
                    if mount:
                        try:
                            usage = psutil.disk_usage(mount)
                        except (OSError, PermissionError):
                            usage = None
                    device["usage"] = None if usage is None else {
                        "percent": usage.percent,
                        "used_bytes": int(usage.used),
                        "free_bytes": int(usage.free),
                        "total_bytes": int(usage.total),
                    }
                return {"available": True, "devices": devices[:24]}

    try:
        partitions = psutil.disk_partitions(all=False)
    except (PermissionError, OSError):
        return {"available": False, "reason": "Platteninformationen nicht verfügbar."}
    devices = []
    seen_mounts: set[str] = set()
    for partition in partitions:
        mount = getattr(partition, "mountpoint", None)
        if not mount or mount in seen_mounts:
            continue
        seen_mounts.add(mount)
        try:
            usage = psutil.disk_usage(mount)
        except (OSError, PermissionError):
            continue
        devices.append({
            "name": getattr(partition, "device", None) or mount,
            "mountpoint": mount,
            "fstype": getattr(partition, "fstype", None),
            "size_bytes": int(usage.total),
            "usage": {
                "percent": usage.percent,
                "used_bytes": int(usage.used),
                "free_bytes": int(usage.free),
                "total_bytes": int(usage.total),
            },
        })
    return {"available": True, "devices": devices[:24]}


def _network_info() -> dict[str, Any]:
    try:
        addresses = psutil.net_if_addrs()
        first = psutil.net_io_counters(pernic=True)
    except (OSError, psutil.Error) as exc:
        return {"available": False, "reason": f"Netzwerkinformationen nicht verfügbar: {exc}"}

    # A short bounded sample gives an instantaneous throughput instead of an
    # since-boot average that is usually not what the user asked for.
    time.sleep(0.2)
    try:
        second = psutil.net_io_counters(pernic=True)
    except (OSError, psutil.Error) as exc:
        return {"available": False, "reason": f"Netzwerkinformationen nicht verfügbar: {exc}"}

    interfaces: list[dict[str, Any]] = []
    for name, addr_entries in addresses.items():
        ipv4 = [entry.address for entry in addr_entries if entry.family == socket.AF_INET]
        ipv6 = [entry.address for entry in addr_entries if entry.family == socket.AF_INET6]
        before = first.get(name)
        after = second.get(name)
        throughput = None
        if before is not None and after is not None:
            rx = max(0, after.bytes_recv - before.bytes_recv) / 0.2 / 1_000_000
            tx = max(0, after.bytes_sent - before.bytes_sent) / 0.2 / 1_000_000
            throughput = {"recv_mbps": rx, "send_mbps": tx}
        interfaces.append({
            "name": name,
            "ipv4": ipv4,
            "ipv6": ipv6,
            "throughput": throughput,
        })

    default_route = None
    ip_command = shutil.which("ip")
    if ip_command:
        result = _run_command([ip_command, "route", "show", "default"], timeout_sec=1.0)
        if result is not None and result.returncode == 0:
            lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
            if lines:
                default_route = lines[0]

    try:
        totals = psutil.net_io_counters()
    except (OSError, psutil.Error):
        totals = None
    return {
        "available": True,
        "interfaces": interfaces[:16],
        "default_route": default_route,
        "total_recv_bytes": int(totals.bytes_recv) if totals is not None else None,
        "total_sent_bytes": int(totals.bytes_sent) if totals is not None else None,
    }


def _system_info() -> dict[str, Any]:
    os_release: dict[str, str] = {}
    try:
        os_release = platform.freedesktop_os_release()
    except (OSError, AttributeError):
        for line in _read_text(Path("/etc/os-release")).splitlines():
            key, _, value = line.partition("=")
            if key and value:
                os_release[key] = value.strip().strip('"')

    try:
        uptime_seconds = max(0.0, time.time() - psutil.boot_time())
    except (OSError, AttributeError):
        uptime_seconds = None

    battery = None
    try:
        battery = psutil.sensors_battery()
    except (AttributeError, NotImplementedError, OSError):
        battery = None

    plasma_version = _command_version(["plasmashell", "--version"])
    gnome_version = _command_version(["gnome-shell", "--version"])
    if plasma_version:
        desktop = "KDE Plasma"
    elif gnome_version:
        desktop = "GNOME"
    else:
        desktop = None

    return {
        "available": True,
        "distribution": os_release.get("PRETTY_NAME") or os_release.get("NAME") or platform.platform(),
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "desktop": desktop,
        "plasma_version": plasma_version,
        "gnome_version": gnome_version,
        "uptime_seconds": uptime_seconds,
        "battery": None if battery is None else {
            "percent": float(battery.percent),
            "secs_left": battery.secsleft,
            "status": str(battery.power_status),
        },
    }


def _services_info() -> dict[str, Any]:
    systemctl = shutil.which("systemctl")
    if not systemctl:
        return {"available": False, "reason": "systemctl nicht verfügbar."}
    result = _run_command(
        [systemctl, "list-units", "--type=service", "--state=running",
         "--no-pager", "--no-legend", "--plain"],
        timeout_sec=3.0,
    )
    if result is None or result.returncode != 0:
        # Older systemd versions do not support --plain.
        result = _run_command(
            [systemctl, "list-units", "--type=service", "--state=running",
             "--no-pager", "--no-legend"],
            timeout_sec=3.0,
        )
    if result is None or result.returncode != 0:
        return {"available": False, "reason": "Laufende Dienste nicht abrufbar."}
    units: list[str] = []
    for line in (result.stdout or "").splitlines():
        parts = line.split()
        if parts:
            units.append(parts[0])
    return {
        "available": True,
        "running_count": len(units),
        "units": units[:30],
        "truncated": len(units) > 30,
    }


def _read_apps_info() -> dict[str, Any]:
    names: set[str] = set()
    for directory in _APPLICATION_DIRS:
        try:
            desktop_files = list(directory.glob("*.desktop"))
        except OSError:
            continue
        for desktop_file in desktop_files:
            try:
                lines = desktop_file.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            plain_name: Optional[str] = None
            localized: dict[str, str] = {}
            for line in lines:
                if line.startswith("Name="):
                    plain_name = line.split("=", 1)[1].strip()
                elif line.startswith("Name[") and "]" in line:
                    language = line.split("[", 1)[1].split("]", 1)[0]
                    localized[language] = line.split("=", 1)[1].strip()
            name = localized.get("de") or localized.get("en") or plain_name
            if name:
                names.add(name)
    return {
        "available": True,
        "count": len(names),
        "applications": sorted(names)[:50],
        "truncated": len(names) > 50,
    }


_READERS: dict[str, Callable[[], dict[str, Any]]] = {
    "cpu": _cpu_info,
    "gpu": _gpu_info,
    "disks": _read_disks_info,
    "network": _network_info,
    "system": _system_info,
    "services": _services_info,
    "apps": _read_apps_info,
}


def clear_system_context_cache() -> None:
    """Clear the bounded per-metric context cache (used by tests)."""
    with _CONTEXT_LOCK:
        _CONTEXT.clear()


def _cached_reader(metric: str, reader: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    now = time.monotonic()
    with _CONTEXT_LOCK:
        entry = _CONTEXT.get(metric)
        if entry is not None and now - entry[0] < _CONTEXT_TTL_SEC:
            return entry[1]
    value = reader()
    with _CONTEXT_LOCK:
        _CONTEXT[metric] = (now, value)
    return value


def _format_uptime(seconds: Optional[float]) -> str:
    if seconds is None:
        return "nicht verfügbar"
    seconds = int(max(0, seconds))
    days, remainder = divmod(seconds, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, _ = divmod(remainder, 60)
    parts = []
    if days:
        parts.append(f"{days} Tag" + ("" if days == 1 else "e"))
    if hours:
        parts.append(f"{hours} Stunde" + ("" if hours == 1 else "n"))
    if minutes or not parts:
        parts.append(f"{minutes} Minute" + ("" if minutes == 1 else "n"))
    return ", ".join(parts)


def _unavailable_reason(data: dict[str, Any], lang: str) -> str:
    reason = str(data.get("reason") or "").strip().rstrip(".")
    return reason or ("nicht verfügbar" if lang == "de" else "unavailable")


def _format_cpu(data: dict[str, Any], lang: str) -> str:
    if not data.get("available"):
        return "CPU-Informationen sind nicht verfügbar." if lang == "de" else "CPU details are unavailable."
    temps = data.get("temperatures") or {}
    temp_text = ""
    if temps:
        temp_text = " Temperatur: " + ", ".join(
            f"{name} {value:.1f} °C" for name, value in list(temps.items())[:3]
        ) + "."
    parts = [
        f"Modell: {data.get('model')}",
        f"{data.get('logical_cores')} logische / {data.get('physical_cores') or 'unbekannt'} physische Kerne",
    ]
    if data.get("frequency_mhz"):
        parts.append(f"Takt: {_num(float(data['frequency_mhz']), 0)} MHz")
    if data.get("usage_percent") is not None:
        parts.append(f"Auslastung: {_num(float(data['usage_percent']))}%")
    if data.get("load_1") is not None:
        parts.append(f"Last: {_num(float(data['load_1']), 2)} / "
                    f"{_num(float(data['load_5']), 2)} / {_num(float(data['load_15']), 2)}")
    return "; ".join(parts) + temp_text


def _format_gpu(data: dict[str, Any], lang: str) -> str:
    if not data.get("available"):
        return f"Grafikkarte: {_unavailable_reason(data, lang)}." if lang == "de" \
            else f"GPU: {_unavailable_reason(data, lang)}."
    parts = []
    for gpu in data.get("gpus") or []:
        detail = f"Grafikkarte: {gpu.get('name')}"
        if gpu.get("vram_mb") is not None:
            detail += f", VRAM {_human_bytes(int(gpu['vram_mb']) * 1024 * 1024)}"
        if gpu.get("vendor"):
            detail += f" ({gpu['vendor']})"
        if gpu.get("driver"):
            detail += f", Treiber {gpu['driver']}"
        if gpu.get("load_percent") is not None:
            detail += f", Auslastung {gpu['load_percent']}%"
        else:
            detail += ", Auslastung nicht verfügbar"
        parts.append(detail + ".")
    return " ".join(parts)


def _format_disks(data: dict[str, Any], lang: str) -> str:
    if not data.get("available"):
        return f"Datenträger: {_unavailable_reason(data, lang)}." if lang == "de" \
            else "Disks: unavailable."
    devices = data.get("devices") or []
    if not devices:
        return "Keine Datenträger gefunden." if lang == "de" else "No disks found."
    parts = []
    for device in devices[:12]:
        name = device.get("name") or "unbekannt"
        size = _human_bytes(device.get("size_bytes"))
        text = f"{name} ({size}"
        if device.get("model"):
            text += f", {device['model']}"
        if device.get("fstype"):
            text += f", {device['fstype']}"
        usage = device.get("usage")
        if usage:
            text += (f", {device.get('mountpoint') or '/'}: "
                    f"{_num(float(usage['percent']))}% belegt, "
                    f"{_human_bytes(int(usage['free_bytes']))} frei")
        text += ")"
        parts.append(text)
    suffix = "" if len(devices) <= 12 else f" und {len(devices) - 12} weitere"
    return "Datenträger: " + "; ".join(parts) + suffix + "." if lang == "de" \
        else "Disks: " + "; ".join(parts) + suffix + "."


def _format_network(data: dict[str, Any], lang: str) -> str:
    if not data.get("available"):
        return f"Netzwerk: {_unavailable_reason(data, lang)}." if lang == "de" \
            else f"Network: {_unavailable_reason(data, lang)}."
    interfaces = data.get("interfaces") or []
    if not interfaces:
        return "Keine Netzwerkkarten gefunden." if lang == "de" else "No network interfaces found."
    parts = []
    for interface in interfaces[:6]:
        addresses = list(interface.get("ipv4") or []) + list(interface.get("ipv6") or [])
        address_text = ", ".join(addresses[:3]) if addresses else "keine Adresse"
        throughput = interface.get("throughput")
        if throughput:
            throughput_text = (f"Durchsatz {_num(float(throughput['recv_mbps']), 2)}/"
                            f"{_num(float(throughput['send_mbps']), 2)} MB/s")
        else:
            throughput_text = "Durchsatz nicht messbar"
        parts.append(f"{interface.get('name')}: {address_text} ({throughput_text})")
    route = data.get("default_route")
    route_text = f" Standardroute: {route}." if route else ""
    total_recv = data.get("total_recv_bytes")
    total_sent = data.get("total_sent_bytes")
    totals = ""
    if total_recv is not None or total_sent is not None:
        totals = " Gesamt seit Boot: " + \
            f"{_human_bytes(int(total_recv)) if total_recv is not None else '?'} empfangen / " \
            f"{_human_bytes(int(total_sent)) if total_sent is not None else '?'} gesendet." \
            if lang == "de" else \
            " Total since boot: " + \
            f"{_human_bytes(int(total_recv)) if total_recv is not None else '?'} received / " \
            f"{_human_bytes(int(total_sent)) if total_sent is not None else '?'} sent."
    prefix = "Netzwerk:" if lang == "de" else "Network:"
    return prefix + " " + "; ".join(parts) + route_text + totals


def _format_system(data: dict[str, Any], lang: str) -> str:
    if not data.get("available"):
        return f"Systeminformationen: {_unavailable_reason(data, lang)}." if lang == "de" \
            else f"System info: {_unavailable_reason(data, lang)}."
    battery = data.get("battery")
    if battery is None:
        battery_text = "Akku: kein Akku oder nicht verfügbar." if lang == "de" \
            else "Battery: not available."
    else:
        status = str(battery.get("status") or "").lower()
        if lang == "de":
            status_text = {"charging": "lädt", "discharging": "entlädt",
                           "full": "voll"} .get(status, status)
            battery_text = (f"Akku: {_num(float(battery.get('percent')), 0)}% "
                            f"({status_text}).")
        else:
            battery_text = (f"Battery: {_num(float(battery.get('percent')), 0)}% "
                            f"({status}).")
    desktop = data.get("desktop") or "unbekannt"
    parts = [
        f"Betriebssystem: {data.get('distribution')} (Kernel {data.get('kernel')}, "
        f"{data.get('architecture')})",
        f"Desktop: {desktop}",
        f"Uptime: {_format_uptime(data.get('uptime_seconds'))}",
        battery_text,
    ]
    if data.get("plasma_version"):
        parts.append(f"Plasma-Version: {data['plasma_version']}")
    if data.get("gnome_version"):
        parts.append(f"GNOME-Version: {data['gnome_version']}")
    return " ".join(parts)


def _format_services(data: dict[str, Any], lang: str) -> str:
    if not data.get("available"):
        return f"Dienste: {_unavailable_reason(data, lang)}." if lang == "de" \
            else f"Services: {_unavailable_reason(data, lang)}."
    count = int(data.get("running_count") or 0)
    units = data.get("units") or []
    if count == 0:
        return "Keine laufenden Dienste gefunden." if lang == "de" else "No running services found."
    preview = ", ".join(units[:10])
    extra = f" und {count - 10} weitere" if count > 10 else ""
    prefix = "Laufende Dienste" if lang == "de" else "Running services"
    return f"{prefix}: {count}{extra} ({preview})."


def _format_apps(data: dict[str, Any], lang: str) -> str:
    if not data.get("available"):
        return f"Anwendungen: {_unavailable_reason(data, lang)}." if lang == "de" \
            else f"Applications: {_unavailable_reason(data, lang)}."
    count = int(data.get("count") or 0)
    apps = data.get("applications") or []
    if count == 0:
        return "Keine installierten Anwendungen gefunden." if lang == "de" \
            else "No installed applications found."
    preview = ", ".join(apps[:10])
    extra = f" und {count - 10} weitere" if count > 10 else ""
    prefix = "Installierte Anwendungen" if lang == "de" else "Installed applications"
    return f"{prefix}: {count}{extra} ({preview})."


def _format_metric(metric: str, data: dict[str, Any], lang: str) -> str:
    if metric == "cpu":
        return _format_cpu(data, lang)
    if metric == "gpu":
        return _format_gpu(data, lang)
    if metric == "disks":
        return _format_disks(data, lang)
    if metric == "network":
        return _format_network(data, lang)
    if metric == "system":
        return _format_system(data, lang)
    if metric == "services":
        return _format_services(data, lang)
    if metric == "apps":
        return _format_apps(data, lang)
    return "Unbekannte Kennzahl." if lang == "de" else "Unknown metric."


class SystemInfoTool(Tool):
    """Read detailed, read-only local system information."""

    @property
    def name(self) -> str:
        return "getSystemInfo"

    @property
    def description(self) -> str:
        return (
            "Read detailed local system information: CPU model/load/temperature, "
            "GPU, disks/partitions, network addresses/throughput, OS/kernel/Plasma "
            "version/uptime/battery, running systemd services and installed "
            "applications. All readers are local and read-only; unavailable data "
            "is reported as unavailable."
        )

    @property
    def inputSchema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "metric": {
                    "type": "string",
                    "enum": ["cpu", "gpu", "disks", "network", "system", "services", "apps", "all"],
                    "description": "Which detail to read. Defaults to 'all'.",
                }
            },
            "required": [],
        }

    def run(self, args: Optional[Dict[str, Any]], context: ToolContext) -> ToolExecutionResult:
        metric = str((args or {}).get("metric") or "all").lower()
        lang = _language(context)
        metrics = list(_READERS) if metric == "all" else [metric]
        if metric not in _READERS and metric != "all":
            return ToolExecutionResult(
                success=False,
                reply_text=None,
                error_message="Unbekannte Systeminformation: " + metric,
            )

        try:
            context.user_print("📊 Lese Systemdetails...")
            sections: list[str] = []
            unavailable = False
            for current_metric in metrics:
                data = _cached_reader(current_metric, _READERS[current_metric])
                if not data.get("available"):
                    unavailable = True
                sections.append(_format_metric(current_metric, data, lang))
            reply = "\n\n".join(sections)
            return ToolExecutionResult(
                success=True,
                reply_text=reply,
                result_metadata={"metric": metric, "unavailable": unavailable},
            )
        except Exception as exc:
            debug_log(f"getSystemInfo failed: {exc}", "tools")
            message = (f"Could not read system details: {exc}" if lang == "en"
                       else f"Systemdetails konnten nicht gelesen werden: {exc}")
            return ToolExecutionResult(success=False, reply_text=None, error_message=message)