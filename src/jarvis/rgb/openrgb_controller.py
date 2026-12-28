"""OpenRGB SDK client for Jarvis peripheral lighting.

Uses the official OpenRGB binary TCP protocol on port 6742 (magic
``ORGB``), not an HTTP/JSON API. The client negotiates protocol v3,
reads controller metadata (name, vendor, type, modes, zones, LEDs and
current colors), and writes per-LED colors with ``UPDATELEDS`` after
switching the device to a static/custom mode. Every write is verified by
re-reading the controller data, so a successful TCP connection alone is
never reported as working RGB.

The client is thread-safe and never blocks indefinitely: all socket
operations use a short timeout, and failures are reported through
``last_error``. The RGB state manager calls it from a background thread.
"""
from __future__ import annotations

import logging
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# OpenRGB SDK defaults
OPENRGB_PORT = 6742
OPENRGB_HOST = "127.0.0.1"

# Official packet magic and the protocol level used by this client.
_MAGIC = b"ORGB"
_PROTOCOL_VERSION = 3

# Packet IDs (OpenRGB NetworkProtocol.h)
_CMD_REQUEST_CONTROLLER_COUNT = 0
_CMD_REQUEST_CONTROLLER_DATA = 1
_CMD_ACK = 10
_CMD_REQUEST_PROTOCOL_VERSION = 40
_CMD_SET_CLIENT_NAME = 50
_CMD_DEVICE_LIST_UPDATED = 100
_CMD_UPDATE_LEDS = 1050
_CMD_UPDATE_ZONE_LEDS = 1051
_CMD_UPDATE_SINGLE_LED = 1052
_CMD_SET_CUSTOM_MODE = 1100
_CMD_UPDATE_MODE = 1101

# ACK statuses
_STATUS_OK = 0
_STATUS_ERROR_GENERIC = 1
_STATUS_ERROR_UNSUPPORTED = 2
_STATUS_ERROR_NOT_ALLOWED = 3
_STATUS_ERROR_INVALID_ID = 4
_STATUS_ERROR_INVALID_DATA = 5

_STATUS_NAMES = {
    _STATUS_OK: "OK",
    _STATUS_ERROR_GENERIC: "generic error",
    _STATUS_ERROR_UNSUPPORTED: "unsupported",
    _STATUS_ERROR_NOT_ALLOWED: "not allowed",
    _STATUS_ERROR_INVALID_ID: "invalid id",
    _STATUS_ERROR_INVALID_DATA: "invalid data",
}

# OpenRGB device type IDs
_DEVICE_TYPES = {
    0: "motherboard", 1: "DRAM", 2: "GPU", 3: "cooler", 4: "LED strip",
    5: "keyboard", 6: "mouse", 7: "mousemat", 8: "headset",
    9: "headset stand", 10: "gamepad", 11: "light", 12: "speaker",
    13: "virtual", 14: "storage", 15: "case", 16: "microphone",
    17: "accessory", 18: "keypad", 19: "unknown",
}

# Zone type IDs
_ZONE_TYPES = {0: "single", 1: "linear", 2: "matrix", 3: "linear loop",
              4: "matrix loop X", 5: "matrix loop Y", 6: "segmented"}


class OpenRGBError(Exception):
    """Base error for OpenRGB SDK communication failures."""


class OpenRGBConnectionError(OpenRGBError):
    """The OpenRGB SDK server could not be reached or the socket broke."""


class OpenRGBProtocolError(OpenRGBError):
    """The server sent a malformed or unsupported packet."""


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
        """Parse ``#RRGGBB`` or ``RRGGBB``."""
        hex_str = hex_str.lstrip("#")
        if len(hex_str) == 6:
            try:
                return cls(
                    int(hex_str[0:2], 16),
                    int(hex_str[2:4], 16),
                    int(hex_str[4:6], 16),
                )
            except ValueError:
                pass
        return cls(0, 0, 0)

    def to_hex(self) -> str:
        return f"#{self.r:02x}{self.g:02x}{self.b:02x}"

    def to_list(self) -> list[int]:
        return [self.r, self.g, self.b]

    def scaled(self, factor: float) -> "RGBColor":
        return RGBColor(
            int(self.r * factor),
            int(self.g * factor),
            int(self.b * factor),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RGBColor):
            return NotImplemented
        return (self.r, self.g, self.b) == (other.r, other.g, other.b)

    def __hash__(self) -> int:
        return hash((self.r, self.g, self.b))


@dataclass
class RGBMode:
    """One supported lighting mode of a device."""

    index: int
    name: str
    value: int
    flags: int
    speed_min: int
    speed_max: int
    brightness_min: int
    brightness_max: int
    colors_min: int
    colors_max: int
    speed: int
    brightness: int
    direction: int
    color_mode: int
    colors: list[RGBColor] = field(default_factory=list)


@dataclass
class RGBZone:
    """A lighting zone on a device."""

    name: str
    type: str
    leds_min: int
    leds_max: int
    leds_count: int
    matrix: Optional[list[list[int]]] = None


@dataclass
class RGBLed:
    """One LED and its last known color."""

    index: int
    name: str
    value: RGBColor


@dataclass
class RGBDevice:
    """OpenRGB controller metadata."""

    id: int
    name: str
    type: str
    vendor: str = ""
    leds_count: int = 0
    zones: list[RGBZone] = field(default_factory=list)
    modes: list[RGBMode] = field(default_factory=list)
    leds: list[RGBLed] = field(default_factory=list)
    colors: list[RGBColor] = field(default_factory=list)
    active_mode: int = 0

    @property
    def total_leds(self) -> int:
        return len(self.leds) or self.leds_count

    def mode_names(self) -> list[str]:
        return [m.name for m in self.modes]


@dataclass
class RGBEffect:
    """A lighting effect with parameters (kept for API compatibility)."""

    name: str
    duration: int = 0
    speed: int = 100
    intensity: int = 100
    palette: list[RGBColor] = field(default_factory=list)


def _pack_string(value: str) -> bytes:
    data = value.encode("utf-8") + b"\x00"
    return struct.pack("<H", len(data)) + data


def _unpack_string(blob: bytes, offset: int) -> tuple[str, int]:
    if offset + 2 > len(blob):
        raise OpenRGBProtocolError("truncated string length")
    length = struct.unpack_from("<H", blob, offset)[0]
    offset += 2
    if offset + length > len(blob):
        raise OpenRGBProtocolError("truncated string data")
    raw = blob[offset:offset + length]
    offset += length
    return raw.split(b"\x00", 1)[0].decode("utf-8", "replace"), offset


def _pack_color(color: RGBColor) -> bytes:
    # RGBColor is 4 bytes on the wire: R, G, B, padding.
    return bytes((color.r, color.g, color.b, 0))


def _unpack_color(blob: bytes, offset: int) -> tuple[RGBColor, int]:
    if offset + 4 > len(blob):
        raise OpenRGBProtocolError("truncated color")
    color = RGBColor(blob[offset], blob[offset + 1], blob[offset + 2])
    return color, offset + 4


def _parse_controller(device_id: int, blob: bytes) -> RGBDevice:
    """Parse a protocol-v3 controller data response."""
    offset = 0

    def u32() -> int:
        nonlocal offset
        if offset + 4 > len(blob):
            raise OpenRGBProtocolError("truncated uint32")
        value = struct.unpack_from("<I", blob, offset)[0]
        offset += 4
        return value

    def i32() -> int:
        nonlocal offset
        if offset + 4 > len(blob):
            raise OpenRGBProtocolError("truncated int32")
        value = struct.unpack_from("<i", blob, offset)[0]
        offset += 4
        return value

    def u16() -> int:
        nonlocal offset
        if offset + 2 > len(blob):
            raise OpenRGBProtocolError("truncated uint16")
        value = struct.unpack_from("<H", blob, offset)[0]
        offset += 2
        return value

    def cstr() -> str:
        nonlocal offset
        value, offset = _unpack_string(blob, offset)
        return value

    data_size = u32()
    if data_size != len(blob) - 4:
        # Some servers include/exclude the size field inconsistently; the
        # authoritative length is the actual packet body. Log but continue.
        logger.debug("OpenRGB data_size mismatch: header=%s actual=%s",
                     data_size, len(blob) - 4)

    device_type = i32()
    name = cstr()
    vendor = cstr()
    description = cstr()
    version = cstr()
    serial = cstr()
    location = cstr()

    num_modes = u16()
    active_mode = i32()
    modes: list[RGBMode] = []
    for index in range(num_modes):
        mode_name = cstr()
        mode_value = i32()
        flags = u32()
        speed_min = u32()
        speed_max = u32()
        brightness_min = u32()
        brightness_max = u32()
        colors_min = u32()
        colors_max = u32()
        speed = u32()
        brightness = u32()
        direction = u32()
        color_mode = u32()
        num_colors = u16()
        colors: list[RGBColor] = []
        for _ in range(num_colors):
            color, offset = _unpack_color(blob, offset)
            colors.append(color)
        modes.append(RGBMode(
            index=index,
            name=mode_name,
            value=mode_value,
            flags=flags,
            speed_min=speed_min,
            speed_max=speed_max,
            brightness_min=brightness_min,
            brightness_max=brightness_max,
            colors_min=colors_min,
            colors_max=colors_max,
            speed=speed,
            brightness=brightness,
            direction=direction,
            color_mode=color_mode,
            colors=colors,
        ))

    num_zones = u16()
    zones: list[RGBZone] = []
    for _ in range(num_zones):
        zone_name = cstr()
        zone_type = i32()
        leds_min = u32()
        leds_max = u32()
        leds_count = u32()
        matrix_len = u16()
        matrix = None
        if matrix_len >= 8:
            height = u32()
            width = u32()
            expected = height * width
            if matrix_len - 8 != expected * 4:
                raise OpenRGBProtocolError(
                    f"zone matrix size mismatch: {matrix_len} vs {expected * 4}"
                )
            matrix = [
                [u32() for _ in range(width)]
                for _ in range(height)
            ]
        elif matrix_len:
            raise OpenRGBProtocolError(f"unsupported zone matrix length {matrix_len}")
        zones.append(RGBZone(
            name=zone_name,
            type=_ZONE_TYPES.get(zone_type, f"unknown({zone_type})"),
            leds_min=leds_min,
            leds_max=leds_max,
            leds_count=leds_count,
            matrix=matrix,
        ))

    num_leds = u16()
    leds: list[RGBLed] = []
    for index in range(num_leds):
        led_name = cstr()
        value, offset = _unpack_color(blob, offset)
        leds.append(RGBLed(index=index, name=led_name, value=value))

    num_colors = u16()
    colors: list[RGBColor] = []
    for _ in range(num_colors):
        color, offset = _unpack_color(blob, offset)
        colors.append(color)

    if offset != len(blob):
        raise OpenRGBProtocolError(
            f"controller data length mismatch: consumed {offset}/{len(blob)}"
        )

    return RGBDevice(
        id=device_id,
        name=name,
        type=_DEVICE_TYPES.get(device_type, f"unknown({device_type})"),
        vendor=vendor,
        leds_count=num_leds,
        zones=zones,
        modes=modes,
        leds=leds,
        colors=colors,
        active_mode=active_mode,
    )


class OpenRGBClient:
    """Binary OpenRGB SDK client (TCP, protocol v3).

    All requests are serialized with a lock. Write commands are followed by
    a controller read-back so callers know whether the colors were actually
    accepted by OpenRGB/the device.
    """

    def __init__(self, host: str = OPENRGB_HOST, port: int = OPENRGB_PORT,
                 timeout: float = 3.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self._sock: Optional[socket.socket] = None
        self._lock = threading.RLock()
        self._connected = False
        self._devices: list[RGBDevice] = []
        self._last_error: Optional[str] = None
        self._protocol_version = 0
        self._custom_mode_devices: set[int] = set()
        # device_id -> (active_mode, mode, original_colors) captured before
        # Jarvis switched the device to a custom/static mode.
        self._original_states: dict[int, tuple[int, Optional[RGBMode], list[RGBColor]]] = {}

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def protocol_version(self) -> int:
        return self._protocol_version

    # ------------------------------------------------------------------
    # Framing / transport
    # ------------------------------------------------------------------
    @staticmethod
    def _frame(device_id: int, command: int, payload: bytes = b"") -> bytes:
        return _MAGIC + struct.pack("<III", device_id, command, len(payload)) + payload

    def _send_raw(self, device_id: int, command: int, payload: bytes = b"") -> None:
        if self._sock is None:
            raise OpenRGBConnectionError("not connected to OpenRGB SDK")
        try:
            self._sock.sendall(self._frame(device_id, command, payload))
        except OSError as exc:
            self._close_locked()
            raise OpenRGBConnectionError(f"OpenRGB send failed: {exc}") from exc

    def _recv_exact(self, size: int) -> bytes:
        if self._sock is None:
            raise OpenRGBConnectionError("not connected to OpenRGB SDK")
        chunks = []
        remaining = size
        while remaining > 0:
            try:
                chunk = self._sock.recv(remaining)
            except socket.timeout as exc:
                self._close_locked()
                raise OpenRGBConnectionError(
                    f"OpenRGB timeout after {self.timeout}s"
                ) from exc
            except OSError as exc:
                self._close_locked()
                raise OpenRGBConnectionError(f"OpenRGB receive failed: {exc}") from exc
            if not chunk:
                self._close_locked()
                raise OpenRGBConnectionError("OpenRGB closed the connection")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _request_locked(self, device_id: int, command: int,
                       payload: bytes = b"") -> bytes:
        """Send a request and return the matching response body.

        Skips device-list-updated notifications and handles ACKs (including
        error statuses). Raises on timeout, malformed frames or ACK errors.
        """
        self._send_raw(device_id, command, payload)
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            header = self._recv_exact(16)
            magic, read_dev, read_cmd, read_size = struct.unpack("<4sIII", header)
            if magic != _MAGIC:
                self._close_locked()
                raise OpenRGBProtocolError(f"bad OpenRGB magic: {magic!r}")
            body = self._recv_exact(read_size) if read_size else b""
            if read_cmd == _CMD_ACK:
                if len(body) >= 8:
                    acked, status = struct.unpack("<II", body[:8])
                    if acked == command and status != _STATUS_OK:
                        status_name = _STATUS_NAMES.get(status, f"status {status}")
                        raise OpenRGBError(f"OpenRGB ACK error: {status_name}")
                continue
            if read_cmd == _CMD_DEVICE_LIST_UPDATED:
                # The device list changed; the next connect() rescans.
                continue
            if read_cmd == command and read_dev == device_id:
                return body
        self._close_locked()
        raise OpenRGBConnectionError(
            f"OpenRGB timeout waiting for response to command {command}"
        )

    def _close_locked(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._connected = False

    # ------------------------------------------------------------------
    # Public connection / discovery
    # ------------------------------------------------------------------
    def connect(self) -> bool:
        """Connect, negotiate protocol v3 and load all controller metadata."""
        with self._lock:
            if self._connected and self._sock is not None:
                return True
            self._close_locked()
            self._devices = []
            self._custom_mode_devices.clear()
            self._protocol_version = 0
            try:
                sock = socket.create_connection((self.host, self.port),
                                               timeout=self.timeout)
                sock.settimeout(self.timeout)
                self._sock = sock
                self._send_raw(0, _CMD_SET_CLIENT_NAME, b"jarvis-rgb\x00")

                version_body = self._request_locked(
                    0, _CMD_REQUEST_PROTOCOL_VERSION,
                    struct.pack("<I", _PROTOCOL_VERSION),
                )
                if len(version_body) < 4:
                    raise OpenRGBProtocolError("empty protocol version response")
                server_version = struct.unpack("<I", version_body[:4])[0]
                if server_version < 3:
                    raise OpenRGBError(
                        f"OpenRGB protocol {server_version} is too old; "
                        f"this client needs protocol 3"
                    )
                self._protocol_version = min(server_version, _PROTOCOL_VERSION)

                count_body = self._request_locked(
                    0, _CMD_REQUEST_CONTROLLER_COUNT
                )
                if len(count_body) < 4:
                    raise OpenRGBProtocolError("empty controller count response")
                count = struct.unpack("<I", count_body[:4])[0]

                devices: list[RGBDevice] = []
                for index in range(count):
                    body = self._request_locked(
                        index,
                        _CMD_REQUEST_CONTROLLER_DATA,
                        struct.pack("<I", self._protocol_version),
                    )
                    devices.append(_parse_controller(index, body))

                self._devices = devices
                self._connected = True
                self._last_error = None
                logger.debug(
                    "OpenRGB connected: %d device(s), protocol %d",
                    len(devices), self._protocol_version,
                )
                return True
            except OpenRGBError as exc:
                self._last_error = str(exc)
                self._close_locked()
                return False
            except OSError as exc:
                self._last_error = f"Cannot reach OpenRGB at {self.host}:{self.port}: {exc}"
                self._close_locked()
                return False

    def disconnect(self, restore: bool = False) -> None:
        """Close the SDK connection, optionally restoring original modes/colors."""
        with self._lock:
            if restore and self._sock is not None:
                for device_id in list(self._original_states):
                    self._restore_original_locked(device_id)
                # Give the server a moment to apply the restore frames.
                time.sleep(0.2)
                self._original_states.clear()
            self._close_locked()

    def get_devices(self) -> list[RGBDevice]:
        """Return a copy of the cached controller metadata."""
        with self._lock:
            return list(self._devices)

    def get_device_by_name(self, name_fragment: str) -> Optional[RGBDevice]:
        """Find a device by case-insensitive name fragment."""
        fragment = name_fragment.lower()
        with self._lock:
            for device in self._devices:
                if fragment in device.name.lower():
                    return device
        return None

    def get_device_by_id(self, device_id: int) -> Optional[RGBDevice]:
        with self._lock:
            for device in self._devices:
                if device.id == device_id:
                    return device
        return None

    def refresh(self) -> bool:
        """Re-read the device list and metadata."""
        with self._lock:
            was_connected = self._connected
            if was_connected:
                self._close_locked()
            return self.connect()

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------
    def _ensure_custom_mode_locked(self, device: RGBDevice) -> None:
        """Switch a device to a static/custom mode once per connection.

        The original active mode and colors are captured first so they can
        be restored on a clean shutdown.
        """
        if device.id not in self._original_states:
            mode = None
            if 0 <= device.active_mode < len(device.modes):
                mode = device.modes[device.active_mode]
            self._original_states[device.id] = (
                device.active_mode,
                mode,
                list(device.colors),
            )
        if device.id in self._custom_mode_devices:
            return
        self._send_locked(device.id, _CMD_SET_CUSTOM_MODE, b"")
        self._custom_mode_devices.add(device.id)

    @staticmethod
    def _pack_mode_v3(mode: RGBMode, colors: list[RGBColor]) -> bytes:
        body = _pack_string(mode.name)
        body += struct.pack("<i", mode.value)
        body += struct.pack("<I", mode.flags)
        body += struct.pack("<II", mode.speed_min, mode.speed_max)
        body += struct.pack("<II", mode.brightness_min, mode.brightness_max)
        body += struct.pack("<II", mode.colors_min, mode.colors_max)
        body += struct.pack("<II", mode.speed, mode.brightness)
        body += struct.pack("<II", mode.direction, mode.color_mode)
        body += struct.pack("<H", len(colors))
        for color in colors:
            body += _pack_color(color)
        return struct.pack("<I", 8 + len(body)) + struct.pack("<i", mode.index) + body

    def _restore_original_locked(self, device_id: int) -> None:
        saved = self._original_states.get(device_id)
        if saved is None or self._sock is None:
            return
        _active_mode, mode, original_colors = saved
        try:
            if mode is not None:
                self._send_locked(
                    device_id,
                    _CMD_UPDATE_MODE,
                    self._pack_mode_v3(mode, mode.colors or original_colors),
                )
            self._send_locked(
                device_id,
                _CMD_UPDATE_LEDS,
                self._led_colors_payload(original_colors),
            )
        except OpenRGBError as exc:
            logger.debug("RGB restore for device %s failed: %s", device_id, exc)

    def _send_locked(self, device_id: int, command: int, payload: bytes = b"") -> None:
        if self._sock is None:
            raise OpenRGBConnectionError("not connected to OpenRGB SDK")
        try:
            self._sock.sendall(self._frame(device_id, command, payload))
        except OSError as exc:
            self._close_locked()
            raise OpenRGBConnectionError(f"OpenRGB send failed: {exc}") from exc

    def _fetch_controller_locked(self, device_id: int) -> RGBDevice:
        body = self._request_locked(
            device_id,
            _CMD_REQUEST_CONTROLLER_DATA,
            struct.pack("<I", self._protocol_version),
        )
        return _parse_controller(device_id, body)

    def verify_device(self, device: RGBDevice, colors: list[RGBColor]) -> bool:
        """Read back the controller color vector without writing."""
        with self._lock:
            if not self._connected or self._sock is None:
                raise OpenRGBConnectionError("not connected to OpenRGB SDK")
            refreshed = self._fetch_controller_locked(device.id)
            return self._colors_match(refreshed, colors)

    def _led_colors_payload(self, colors: list[RGBColor]) -> bytes:
        body = struct.pack("<H", len(colors))
        for color in colors:
            body += _pack_color(color)
        # data_size includes itself, then the u16 count and colors.
        return struct.pack("<I", 4 + len(body)) + body

    def set_leds(self, device: RGBDevice, colors: list[RGBColor],
                *, verify: bool = True) -> bool:
        """Set every LED on a device and verify by reading controller data.

        Returns True only when the read-back matches the requested colors.
        """
        with self._lock:
            if not self._connected or self._sock is None:
                raise OpenRGBConnectionError("not connected to OpenRGB SDK")
            if len(colors) != device.total_leds:
                raise OpenRGBError(
                    f"LED count mismatch for {device.name}: "
                    f"got {len(colors)}, device has {device.total_leds}"
                )
            try:
                self._ensure_custom_mode_locked(device)
                self._send_locked(device.id, _CMD_UPDATE_LEDS,
                                 self._led_colors_payload(colors))
                if not verify:
                    return True
                # The server may apply colors asynchronously; retry briefly.
                last_error = None
                for attempt in range(3):
                    if attempt:
                        time.sleep(0.1)
                    refreshed = self._fetch_controller_locked(device.id)
                    if self._colors_match(refreshed, colors):
                        # Refresh the cached metadata (active mode/colors).
                        index = self._index_of(device.id)
                        if index is not None and index < len(self._devices):
                            self._devices[index] = refreshed
                        return True
                    last_error = "read-back colors do not match"
                raise OpenRGBError(
                    f"OpenRGB did not apply colors to {device.name}: {last_error}"
                )
            except OpenRGBError as exc:
                self._last_error = str(exc)
                raise
            except OSError as exc:
                self._last_error = f"OpenRGB write failed: {exc}"
                self._close_locked()
                raise OpenRGBConnectionError(self._last_error) from exc

    def _index_of(self, device_id: int) -> Optional[int]:
        for index, device in enumerate(self._devices):
            if device.id == device_id:
                return index
        return None

    @staticmethod
    def _colors_match(device: RGBDevice, colors: list[RGBColor]) -> bool:
        if len(colors) != device.total_leds:
            return False
        # The controller's color vector is the authoritative current color
        # state after an UpdateLEDs packet. In protocol v3 the per-LED
        # ``value`` field is not a reliable RGB echo, so prefer ``colors``.
        if len(device.colors) == len(colors):
            return all(color == expected for color, expected in zip(device.colors, colors))
        if device.leds and len(device.leds) == len(colors):
            return all(led.value == expected for led, expected in zip(device.leds, colors))
        return False

    def set_device_color(self, device: RGBDevice, color: RGBColor,
                        zone: Optional[dict] = None) -> bool:
        """Set all LEDs (or one zone) to a solid color.

        ``zone`` is accepted for API compatibility; when provided, it must
        contain ``leds`` (indices) and ``leds_count``. The common Jarvis path
        uses all LEDs.
        """
        total = device.total_leds
        if zone is not None:
            led_indices = zone.get("leds")
            if not led_indices:
                return False
            colors = [RGBColor(0, 0, 0) for _ in range(total)]
            for index in led_indices:
                if 0 <= index < total:
                    colors[index] = color
        else:
            colors = [color for _ in range(total)]
        try:
            return self.set_leds(device, colors)
        except OpenRGBError as exc:
            self._last_error = str(exc)
            return False

    def apply_effect(self, device: RGBDevice, effect: dict) -> bool:
        """Apply a solid effect palette.

        OpenRGB effects are device-specific; Jarvis uses direct per-LED
        colors instead. This compatibility entry point applies the first
        palette color (or the effect name is ignored) to all LEDs.
        """
        palette = effect.get("palette") or []
        if palette:
            color = RGBColor(
                palette[0].get("r", 0),
                palette[0].get("g", 0),
                palette[0].get("b", 0),
            )
        else:
            color = RGBColor(0, 0, 0)
        return self.set_device_color(device, color)

    def diagnose(self) -> dict:
        """Return a structured diagnostic snapshot for logs/UI."""
        with self._lock:
            return {
                "connected": self._connected,
                "host": self.host,
                "port": self.port,
                "protocol_version": self._protocol_version,
                "last_error": self._last_error,
                "device_count": len(self._devices),
                "devices": [
                    {
                        "id": device.id,
                        "name": device.name,
                        "type": device.type,
                        "vendor": device.vendor,
                        "active_mode": device.active_mode,
                        "mode_names": device.mode_names(),
                        "zones": [
                            {
                                "name": zone.name,
                                "type": zone.type,
                                "leds_min": zone.leds_min,
                                "leds_max": zone.leds_max,
                                "leds_count": zone.leds_count,
                            }
                            for zone in device.zones
                        ],
                        "leds_count": device.total_leds,
                        "colors": [color.to_hex() for color in device.colors[:8]],
                    }
                    for device in self._devices
                ],
            }