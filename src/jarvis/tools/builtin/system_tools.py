"""Deterministic local system tools.

These tools perform cheap, local operations (system statistics, launching
applications, volume control and Home Assistant light commands). They never
call an LLM and never read or write outside the explicit allow-lists below.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

import psutil

from ...debug import debug_log
from ..base import Tool, ToolContext
from ..types import ToolExecutionResult


# Explicit application allow-list. Names map to executables found on PATH;
# arbitrary command strings are never passed to a shell.
_APPS = {
    "firefox": "firefox",
    "firefox-esr": "firefox-esr",
    "chromium": "chromium",
    "google-chrome": "google-chrome",
    "code": "code",
    "terminal": "x-terminal-emulator",
    "nautilus": "nautilus",
    "calc": "gnome-calculator",
    "vlc": "vlc",
}


def _language(context: ToolContext) -> str:
    return "en" if str(getattr(context, "language", "") or "").lower().startswith("en") else "de"


def _num(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _memory_reply(context: ToolContext, mem: Any) -> str:
    lang = _language(context)
    if lang == "en":
        return (f"RAM: {_num(mem.percent)}% used "
                f"({mem.available / (1024 ** 3):.1f} of {mem.total / (1024 ** 3):.1f} GB available).")
    return (f"RAM: {_num(mem.percent)}% belegt "
            f"({mem.available / (1024 ** 3):.1f} von {mem.total / (1024 ** 3):.1f} GB frei).")


def _cpu_reply(context: ToolContext, percent: float) -> str:
    lang = _language(context)
    if lang == "en":
        return f"CPU usage: {_num(percent)}% across {os.cpu_count() or 1} logical processors."
    return f"CPU-Auslastung: {_num(percent)}% auf {os.cpu_count() or 1} logischen Kernen."


_PSEUDO_FILESYSTEMS = frozenset({
    "autofs", "binfmt_misc", "cgroup", "cgroup2", "configfs", "debugfs",
    "devpts", "devtmpfs", "fusectl", "hugetlbfs", "mqueue", "overlay",
    "proc", "pstore", "ramfs", "rpc_pipefs", "securityfs", "squashfs",
    "sysfs", "tmpfs", "tracefs",
})


def _disk_reply(context: ToolContext, usage: Any, mountpoint: str) -> str:
    lang = _language(context)
    if lang == "en":
        return (f"Disk on {mountpoint}: {_num(usage.percent)}% used "
                f"({_num(usage.used / (1024 ** 3))} of "
                f"{_num(usage.total / (1024 ** 3))} GB used, "
                f"{_num(usage.free / (1024 ** 3))} GB free).")
    return (f"Platten auf {mountpoint}: {_num(usage.percent)}% belegt "
            f"({_num(usage.used / (1024 ** 3))} von "
            f"{_num(usage.total / (1024 ** 3))} GB belegt, "
            f"{_num(usage.free / (1024 ** 3))} GB frei).")


def _disk_text(context: ToolContext) -> tuple[Optional[str], Optional[str]]:
    """Return (reply, error) for the real local disk filesystem.

    Uses ``psutil.disk_partitions()`` to discover mount points and
    ``psutil.disk_usage(mount)`` for each one. It never reads
    ``mount_point`` from a ``disk_usage`` result (that object has no such
    attribute) and skips pseudo/duplicate mounts.
    """
    try:
        partitions = psutil.disk_partitions(all=False)
    except (PermissionError, OSError) as exc:
        message = (f"Disk partitions unavailable: {exc}" if _language(context) == "en"
                   else f"Platteninformationen nicht verfügbar: {exc}")
        return None, message

    seen_mounts: set[str] = set()
    candidates: list[tuple[str, str, str]] = []
    for part in partitions:
        mount = getattr(part, "mountpoint", None)
        device = getattr(part, "device", None) or ""
        fstype = (getattr(part, "fstype", None) or "").lower()
        if not mount or mount in seen_mounts:
            continue
        if fstype in _PSEUDO_FILESYSTEMS:
            continue
        if device.startswith("/dev/") and ("loop" in device or "zram" in device):
            continue
        seen_mounts.add(mount)
        candidates.append((device, mount, fstype))

    if not candidates:
        candidates = [("", "/", "")]

    preferred = next((item for item in candidates if item[1] == "/"), None) or candidates[0]
    errors: list[str] = []
    for _device, mount, _fstype in ([preferred, *([c for c in candidates if c is not preferred])]):
        try:
            usage = psutil.disk_usage(mount)
        except (PermissionError, OSError, FileNotFoundError) as exc:
            errors.append(f"{mount}: {exc}")
            continue
        return _disk_reply(context, usage, mount), None
    message = (f"Disk usage unavailable ({'; '.join(errors)})"
               if _language(context) == "en"
               else f"Plattenbelegung nicht verfügbar ({'; '.join(errors)})")
    return None, message


def _temperature_reply(context: ToolContext, readings: Dict[str, list]) -> str:
    lang = _language(context)
    values: list[str] = []
    for name, entries in readings.items():
        for entry in entries:
            current = getattr(entry, "current", None)
            if current is not None:
                values.append(f"{name}: {current:.1f} °C")
                break
    if not values:
        if lang == "en":
            return "No temperature sensors are available on this machine."
        return "Auf diesem Rechner sind keine Temperatursensoren verfügbar."
    if lang == "en":
        return "Temperature sensors: " + "; ".join(values) + "."
    return "Temperatursensoren: " + "; ".join(values) + "."


def _process_reply(context: ToolContext, processes: list) -> str:
    lang = _language(context)
    if not processes:
        if lang == "en":
            return "No running processes were returned."
        return "Es wurden keine laufenden Prozesse zurückgegeben."
    top = sorted(processes, key=lambda p: p.get("cpu_percent", 0.0), reverse=True)[:5]
    lines = []
    for proc in top:
        name = proc.get("name") or "unbekannt"
        cpu = proc.get("cpu_percent", 0.0)
        mem = proc.get("memory_percent", 0.0)
        lines.append(f"{name} ({_num(cpu)}% CPU, {_num(mem)}% RAM)")
    if lang == "en":
        return f"{len(processes)} processes running. Top five: " + "; ".join(lines) + "."
    return f"{len(processes)} Prozesse laufen. Die fünf meistbelasteten: " + "; ".join(lines) + "."


class SystemStatsTool(Tool):
    """Read local CPU, RAM, disk and temperature data without an LLM."""

    @property
    def name(self) -> str:
        return "getSystemStats"

    @property
    def description(self) -> str:
        return (
            "Read local PC statistics: CPU usage, RAM usage, disk space and "
            "available temperature sensors. Use for questions like 'how much "
            "RAM is used', 'how warm is my PC' or 'how much disk space is free'. "
            "Returns a ready-to-say German or English answer."
        )

    @property
    def inputSchema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "metric": {
                    "type": "string",
                    "enum": ["cpu", "ram", "disk", "temperature", "processes", "all"],
                    "description": "Which statistic to read. Defaults to 'all'.",
                }
            },
            "required": [],
        }

    def run(self, args: Optional[Dict[str, Any]], context: ToolContext) -> ToolExecutionResult:
        metric = str((args or {}).get("metric") or "all").lower()
        context.user_print("📊 Lese Systemwerte...")
        try:
            if metric in ("cpu", "all"):
                # First call is since boot; use a short blocking sample for
                # an instantaneous reading, which is what users expect.
                percent = psutil.cpu_percent(interval=0.1 if metric == "all" else None)
                cpu_text = _cpu_reply(context, percent)
            else:
                cpu_text = ""

            if metric in ("ram", "all"):
                mem = psutil.virtual_memory()
                ram_text = _memory_reply(context, mem)
            else:
                ram_text = ""

            if metric in ("disk", "all"):
                disk_text, disk_error = _disk_text(context)
            else:
                disk_text, disk_error = "", None

            if metric in ("temperature", "all"):
                try:
                    readings = psutil.sensors_temperatures() or {}
                except (AttributeError, NotImplementedError, OSError):
                    readings = {}
                temp_text = _temperature_reply(context, readings)
            else:
                temp_text = ""

            if metric in ("processes", "all"):
                procs = []
                for proc in psutil.process_iter(["pid", "name"]):
                    try:
                        procs.append({
                            "pid": proc.info["pid"],
                            "name": proc.info["name"],
                            "cpu_percent": psutil.Process(proc.info["pid"]).cpu_percent(interval=None),
                            "memory_percent": psutil.Process(proc.info["pid"]).memory_percent(),
                        })
                    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                        continue
                process_text = _process_reply(context, procs)
            else:
                process_text = ""

            if disk_error and metric == "disk":
                return ToolExecutionResult(
                    success=False,
                    reply_text=None,
                    error_message=disk_error or "Disk usage unavailable",
                )
            parts = [part for part in (cpu_text, ram_text, disk_text, temp_text, process_text) if part]
            if disk_error:
                parts.append(f"Disk note: {disk_error}" if _language(context) == "en"
                             else f"Plattenhinweis: {disk_error}")
            reply = " ".join(parts)
            return ToolExecutionResult(success=True, reply_text=reply)
        except Exception as exc:
            debug_log(f"getSystemStats failed: {exc}", "tools")
            lang = _language(context)
            message = (f"Could not read system statistics: {exc}" if lang == "en"
                       else f"Systemwerte konnten nicht gelesen werden: {exc}")
            return ToolExecutionResult(success=False, reply_text=None, error_message=message)


class LaunchAppTool(Tool):
    """Launch a small allow-list of local applications."""

    @property
    def name(self) -> str:
        return "launchApp"

    @property
    def description(self) -> str:
        return (
            "Launch a local application by name (for example Firefox, a terminal "
            "or the file manager). Only known applications are accepted; "
            "arbitrary commands are not executed."
        )

    @property
    def inputSchema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "app": {
                    "type": "string",
                    "description": "Application name, e.g. 'firefox', 'terminal' or 'nautilus'.",
                }
            },
            "required": ["app"],
        }

    def run(self, args: Optional[Dict[str, Any]], context: ToolContext) -> ToolExecutionResult:
        requested = str((args or {}).get("app") or "").strip().lower()
        executable = _APPS.get(requested)
        if executable is None:
            lang = _language(context)
            message = (f"I cannot launch '{requested}'; only known applications are allowed."
                       if lang == "en" else
                       f"Ich kann „{requested}“ nicht starten; nur bekannte Anwendungen sind erlaubt.")
            return ToolExecutionResult(success=False, reply_text=None, error_message=message)
        path = shutil.which(executable)
        if not path:
            lang = _language(context)
            message = (f"{executable} is not installed on this computer."
                       if lang == "en" else
                       f"{executable} ist auf diesem Rechner nicht installiert.")
            return ToolExecutionResult(success=False, reply_text=None, error_message=message)
        try:
            subprocess.Popen(
                [path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            lang = _language(context)
            if lang == "en":
                return ToolExecutionResult(success=True, reply_text=f"Launched {requested}.")
            return ToolExecutionResult(success=True, reply_text=f"{requested} gestartet.")
        except Exception as exc:
            debug_log(f"launchApp failed: {exc}", "tools")
            lang = _language(context)
            message = (f"Could not start {requested}: {exc}" if lang == "en"
                       else f"{requested} konnte nicht gestartet werden: {exc}")
            return ToolExecutionResult(success=False, reply_text=None, error_message=message)


class SetVolumeTool(Tool):
    """Set or query the default sink volume via pactl/amixer."""

    @property
    def name(self) -> str:
        return "setVolume"

    @property
    def description(self) -> str:
        return (
            "Set, raise, lower or query the system output volume. Use for "
            "'louder', 'quieter', 'set volume to 50' or 'how loud is it'. "
            "Also use for German phrases such as 'Lautstärke auf Maximum', "
            "'Lautstärke auf 50 Prozent', 'lauter', 'leiser', 'Ton stumm' "
            "or 'wie laut ist es'. Returns a ready-to-say answer."
        )

    @property
    def inputSchema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["get", "set", "up", "down"],
                    "description": "Operation to perform.",
                },
                "percent": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 100,
                    "description": "Target volume for action 'set' (0–100).",
                },
            },
            "required": ["action"],
        }

    def _run_cli(self, args: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(args, check=True, capture_output=True, text=True, timeout=5)

    @staticmethod
    def _coerce_percent(value: Any) -> Optional[int]:
        """Accept integers and model/ASR strings such as 'maximum' or '50 Prozent'."""
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return max(0, min(100, int(value)))
        text = str(value).strip().casefold()
        if text in {"max", "maximum", "voll", "100"}:
            return 100
        if text in {"min", "minimum", "null", "stumm", "0"}:
            return 0
        match = re.search(r"\d{1,3}", text)
        if not match:
            return None
        return max(0, min(100, int(match.group(0))))

    def run(self, args: Optional[Dict[str, Any]], context: ToolContext) -> ToolExecutionResult:
        action = str((args or {}).get("action") or "get").lower()
        percent = (args or {}).get("percent")
        lang = _language(context)

        if shutil.which("pactl"):
            def apply(value: Optional[int]) -> str:
                if value is None:
                    result = self._run_cli(["pactl", "get-sink-volume", "@DEFAULT_SINK@"])
                    for token in result.stdout.split():
                        if token.endswith("%"):
                            return f"Volume: {token.rstrip('%')}%." if lang == "en" else f"Lautstärke: {token.rstrip('%')}%."
                target = f"{value}%"
                self._run_cli(["pactl", "set-sink-volume", "@DEFAULT_SINK@", target])
                return (f"Volume set to {target}." if lang == "en" else f"Lautstärke auf {target} gesetzt.")
        elif shutil.which("amixer"):
            def apply(value: Optional[int]) -> str:
                if value is None:
                    result = self._run_cli(["amixer", "-D", "pulse", "get", "Master"])
                    for token in result.stdout.replace(",", " ").split():
                        if token.endswith("%"):
                            return f"Volume: {token.rstrip('%')}%." if lang == "en" else f"Lautstärke: {token.rstrip('%')}%."
                target = f"{value}%"
                self._run_cli(["amixer", "-D", "pulse", "sset", "Master", target])
                return (f"Volume set to {target}." if lang == "en" else f"Lautstärke auf {target} gesetzt.")
        else:
            message = ("No supported volume control found (install pulseaudio-utils or ALSA)."
                       if lang == "en" else
                       "Keine unterstützte Lautstärkesteuerung gefunden (pulseaudio-utils oder ALSA installieren).")
            return ToolExecutionResult(success=False, reply_text=None, error_message=message)

        try:
            if action == "get":
                reply = apply(None)
            elif action == "set":
                percent = self._coerce_percent((args or {}).get("percent"))
                if percent is None:
                    raise ValueError("percent is required for action 'set'")
                reply = apply(percent)
            elif action == "up":
                current = apply(None)
                # Parse the current percentage and raise by 5.
                match = re.search(r"(\d+)%", current)
                current_value = int(match.group(1)) if match else 50
                reply = apply(min(100, current_value + 5))
            elif action == "down":
                current = apply(None)
                match = re.search(r"(\d+)%", current)
                current_value = int(match.group(1)) if match else 50
                reply = apply(max(0, current_value - 5))
            else:
                raise ValueError(f"Unknown action: {action}")
            return ToolExecutionResult(success=True, reply_text=reply)
        except Exception as exc:
            debug_log(f"setVolume failed: {exc}", "tools")
            message = (f"Could not change volume: {exc}" if lang == "en"
                       else f"Lautstärke konnte nicht geändert werden: {exc}")
            return ToolExecutionResult(success=False, reply_text=None, error_message=message)


class SetLightTool(Tool):
    """Control a Home Assistant light via the authenticated REST API."""

    @property
    def name(self) -> str:
        return "setLight"

    @property
    def description(self) -> str:
        return (
            "Turn a Home Assistant light on, off or toggle it. Use for "
            "'turn the light on/off'. Requires a Home Assistant URL, token "
            "file and light entity configured in Jarvis Settings."
        )

    @property
    def inputSchema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["on", "off", "toggle"]},
                "entity_id": {"type": "string", "description": "Optional light entity ID."},
            },
            "required": ["action"],
        }

    def run(self, args: Optional[Dict[str, Any]], context: ToolContext) -> ToolExecutionResult:
        import requests

        action = str((args or {}).get("action") or "toggle").lower()
        entity_id = str((args or {}).get("entity_id") or "").strip()
        cfg = context.cfg
        base = str(getattr(cfg, "home_assistant_url", "") or "").rstrip("/")
        token_file = str(getattr(cfg, "home_assistant_token_file", "") or "")
        entity_id = entity_id or str(getattr(cfg, "home_assistant_light_entity", "") or "").strip()
        if not base or not token_file or not entity_id:
            message = ("Home Assistant is not configured for light control. "
                       "Set the URL, token file and light entity in Settings."
                       if _language(context) == "en" else
                       "Home Assistant ist für die Lichtsteuerung nicht konfiguriert. "
                       "URL, Token-Datei und Lichtentität in den Einstellungen setzen.")
            return ToolExecutionResult(success=False, reply_text=None, error_message=message)

        try:
            token = Path(token_file).expanduser().read_text().strip()
        except OSError as exc:
            message = (f"Could not read the Home Assistant token: {exc}"
                       if _language(context) == "en" else
                       f"Token-Datei für Home Assistant konnte nicht gelesen werden: {exc}")
            return ToolExecutionResult(success=False, reply_text=None, error_message=message)

        service = {"on": "turn_on", "off": "turn_off", "toggle": "toggle"}.get(action)
        if service is None:
            message = f"Unknown light action: {action}" if _language(context) == "en" else f"Unbekannte Lichtaktion: {action}"
            return ToolExecutionResult(success=False, reply_text=None, error_message=message)

        try:
            response = requests.post(
                f"{base}/api/services/light/{service}",
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                json={"entity_id": entity_id},
                timeout=(5, 15),
            )
            if response.status_code == 401:
                message = "Home Assistant rejected the token. Update the token file."
                return ToolExecutionResult(success=False, reply_text=None, error_message=message)
            if response.status_code >= 400:
                message = (f"Home Assistant returned HTTP {response.status_code} for {entity_id}."
                           if _language(context) == "en" else
                           f"Home Assistant antwortete mit HTTP {response.status_code} für {entity_id}.")
                return ToolExecutionResult(success=False, reply_text=None, error_message=message)
            if action == "on":
                text = f"Light {entity_id} turned on." if _language(context) == "en" else f"Licht {entity_id} eingeschaltet."
            elif action == "off":
                text = f"Light {entity_id} turned off." if _language(context) == "en" else f"Licht {entity_id} ausgeschaltet."
            else:
                text = f"Light {entity_id} toggled." if _language(context) == "en" else f"Licht {entity_id} umgeschaltet."
            return ToolExecutionResult(success=True, reply_text=text)
        except Exception as exc:
            debug_log(f"setLight failed: {exc}", "tools")
            message = (f"Could not reach Home Assistant: {exc}" if _language(context) == "en"
                       else f"Home Assistant nicht erreichbar: {exc}")
            return ToolExecutionResult(success=False, reply_text=None, error_message=message)