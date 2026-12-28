"""OpenRGB client for Jarvis peripheral lighting synchronization.

Connects to the OpenRGB SDK server (default port 6742) and reads/writes
LED colors on selected devices. All communication is done over HTTP JSON
endpoints, with no direct USB/HID access required (OpenRGB handles that).

The controller runs in a background thread and never blocks the GUI or
audio thread. If OpenRGB is unavailable or errors, Jarvis continues
normally without lighting changes.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import requests

logger = logging.getLogger(__name__)

# OpenRGB SDK default port
OPENRGB_PORT = 6742
OPENRGB_URL = f"http://127.0.0.1:{OPENRGB_PORT}"

# Request timeout for OpenRGB calls (short to avoid blocking)
REQUEST_TIMEOUT = 2.0


class OpenRGBError(Exception):
    """Raised when OpenRGB communication fails."""


class OpenRGBConnectionError(OpenRGBError):
    """Raised when the OpenRGB server is unreachable."""


@dataclass
class RGBColor:
    """RGB color with 0-255 values per channel."""

    r: int = 0
    g: int = 0
    b: int = 0

    def __post_init__(self) -> None:
        self.r = max(0, min(255, int(self.r)))
        self.g = max(0, min(255, int(self.g)))
        self.b = max(0, min(255, int(self.b)))

    @classmethod
    def from_hex(cls, hex_str: str) -> "RGBColor":
        """Parse '#RRGGBB' or 'RRGGBB' into an RGBColor."""
        hex_str = hex_str.lstrip("#")
        if len(hex_str) == 6:
            try:
                r = int(hex_str[0:2], 16)
                g = int(hex_str[2:4], 16)
                b = int(hex_str[4:6], 16)
                return cls(r, g, b)
            except ValueError:
                pass
        return cls(0, 0, 0)

    def to_hex(self) -> str:
        """Return '#RRGGBB' format."""
        return f"#{self.r:02x}{self.g:02x}{self.b:02x}"

    def to_list(self) -> list[int]:
        """Return [r, g, b] for OpenRGB API."""
        return [self.r, self.g, self.b]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RGBColor):
            return NotImplemented
        return self.r == other.r and self.g == other.g and self.b == other.b

    def __hash__(self) -> int:
        return hash((self.r, self.g, self.b))


@dataclass
class RGBDevice:
    """OpenRGB device metadata."""

    id: int
    name: str
    type: str
    leds_count: int = 0
    zones: list[dict] = field(default_factory=list)


@dataclass
class RGBZone:
    """An LED zone on a device."""

    name: str
    zone_type: str  # "LED" or "GFX"
    leds: list[int] = field(default_factory=list)


@dataclass
class RGBEffect:
    """A lighting effect with parameters."""

    name: str
    duration: int = 0  # ms, 0 = infinite
    speed: int = 100
    intensity: int = 100
    palette: list[RGBColor] = field(default_factory=list)


class OpenRGBClient:
    """HTTP client for the OpenRGB SDK."""

    def __init__(self, host: str = "127.0.0.1", port: int = OPENRGB_PORT,
                 timeout: float = REQUEST_TIMEOUT):
        self.host = host
        self.port = port
        self.timeout = timeout
        self._session = requests.Session()
        self._connected = False
        self._devices: list[RGBDevice] = []
        self._last_error: Optional[str] = None

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def _url(self, endpoint: str) -> str:
        return f"http://{self.host}:{self.port}/{endpoint}"

    def _post(self, endpoint: str, data: dict) -> dict:
        try:
            resp = self._session.post(
                self._url(endpoint),
                json=data,
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                self._last_error = f"HTTP {resp.status_code} on {endpoint}"
                self._connected = False
                raise OpenRGBConnectionError(self._last_error)
            return resp.json()
        except requests.exceptions.ConnectionError as exc:
            self._last_error = f"Connection refused on port {self.port}"
            self._connected = False
            raise OpenRGBConnectionError(self._last_error) from exc
        except requests.exceptions.Timeout as exc:
            self._last_error = f"Timeout on {endpoint}"
            self._connected = False
            raise OpenRGBConnectionError(self._last_error) from exc
        except json.JSONDecodeError as exc:
            self._last_error = f"Invalid JSON response from {endpoint}"
            self._connected = False
            raise OpenRGBError(self._last_error) from exc

    def _get(self, endpoint: str) -> dict:
        try:
            resp = self._session.get(self._url(endpoint), timeout=self.timeout)
            if resp.status_code != 200:
                self._last_error = f"HTTP {resp.status_code} on {endpoint}"
                self._connected = False
                raise OpenRGBConnectionError(self._last_error)
            return resp.json()
        except requests.exceptions.ConnectionError as exc:
            self._last_error = f"Connection refused on port {self.port}"
            self._connected = False
            raise OpenRGBConnectionError(self._last_error) from exc
        except requests.exceptions.Timeout as exc:
            self._last_error = f"Timeout on {endpoint}"
            self._connected = False
            raise OpenRGBConnectionError(self._last_error) from exc
        except json.JSONDecodeError as exc:
            self._last_error = f"Invalid JSON response from {endpoint}"
            self._connected = False
            raise OpenRGBError(self._last_error) from exc

    def connect(self) -> bool:
        """Test connection and load device list. Returns True on success."""
        try:
            data = self._get("get_devices")
            self._devices = []
            for dev in data.get("devicelist", []):
                zones = []
                for zone in dev.get("zones", []):
                    zones.append({
                        "name": zone.get("name", "Unknown"),
                        "type": zone.get("type", "LED"),
                        "leds": zone.get("leds", []),
                    })
                self._devices.append(RGBDevice(
                    id=dev.get("id", 0),
                    name=dev.get("name", "Unknown"),
                    type=dev.get("type", "Unknown"),
                    leds_count=dev.get("ledsCount", 0),
                    zones=zones,
                ))
            self._connected = True
            self._last_error = None
            logger.debug(f"OpenRGB connected: {len(self._devices)} devices")
            return True
        except OpenRGBError:
            return False

    def disconnect(self) -> None:
        """Close the connection."""
        try:
            self._session.close()
        except Exception:
            pass
        self._connected = False

    def get_devices(self) -> list[RGBDevice]:
        """Return cached device list."""
        return self._devices.copy()

    def get_device_by_name(self, name_fragment: str) -> Optional[RGBDevice]:
        """Find a device by name fragment (case-insensitive)."""
        fragment = name_fragment.lower()
        for dev in self._devices:
            if fragment in dev.name.lower():
                return dev
        return None

    def get_device_by_id(self, device_id: int) -> Optional[RGBDevice]:
        """Find a device by its OpenRGB ID."""
        for dev in self._devices:
            if dev.id == device_id:
                return dev
        return None

    def set_device_color(self, device: RGBDevice, color: RGBColor,
                         zone: Optional[dict] = None) -> bool:
        """Set a color on a device (and optionally a specific zone).

        If zone is None, sets all LEDs on the device to the color.
        Returns True on success.
        """
        if not self._connected:
            return False

        data = {
            "id": device.id,
            "command": "leds_set",
        }

        if zone is None:
            # Set all LEDs on device
            data["value"] = {
                "mode": "Direct",
                "duration": 0,
                "speed": 100,
                "intensity": 100,
                "palette": [{"r": color.r, "g": color.g, "b": color.b}],
                "leds": [
                    {"index": i, "r": color.r, "g": color.g, "b": color.b}
                    for i in range(device.leds_count)
                ],
            }
        else:
            # Set only the specified zone
            zone_index = zone.get("index", 0)
            data["value"] = {
                "mode": "Direct",
                "duration": 0,
                "speed": 100,
                "intensity": 100,
                "palette": [{"r": color.r, "g": color.g, "b": color.b}],
                "leds": [
                    {"index": led, "r": color.r, "g": color.g, "b": color.b}
                    for led in zone.get("leds", [])
                ],
            }

        try:
            self._post("leds_set", data)
            return True
        except OpenRGBError:
            return False

    def apply_effect(self, device: RGBDevice, effect: dict) -> bool:
        """Apply a lighting effect to a device.

        Effect dict format: {"name": "...", "duration": ms, "speed": 0-100,
        "intensity": 0-100, "palette": [{"r","g","b"}, ...]}
        """
        if not self._connected:
            return False

        data = {
            "id": device.id,
            "command": "effects_apply",
            "value": effect,
        }

        try:
            self._post("effects_apply", data)
            return True
        except OpenRGBError:
            return False

    def shutdown(self) -> None:
        """Disconnect and clean up."""
        self.disconnect()