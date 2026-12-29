"""Read-only diagnostics for the Jarvis/OpenRGB integration.

The diagnostic never writes colors or changes device profiles. It prints the
same metadata the settings UI uses, plus the zones, LED count and supported
modes required when checking whether the real hardware is visible.
"""
from __future__ import annotations

import argparse
from typing import Optional, Sequence

from .openrgb_controller import OpenRGBClient, RGBDevice

DEFAULT_TARGETS: tuple[str, ...] = ("hyperx alloy elite", "kone aimo")


def _zones(device: RGBDevice) -> str:
    if not device.zones:
        return "none"
    return "; ".join(
        f"{zone.name} ({zone.type}, {zone.leds_count} LEDs)"
        for zone in device.zones
    )


def format_device(device: RGBDevice) -> str:
    """Format one device as the diagnostic block used by humans and logs."""
    return "\n".join(
        (
            f"[RGB] Device: {device.name}",
            f"[RGB] Manufacturer: {device.vendor or 'unknown'}",
            f"[RGB] Zones: {_zones(device)}",
            f"[RGB] LEDs: {device.total_leds}",
            f"[RGB] Supported modes: {', '.join(device.mode_names()) or 'none'}",
        )
    )


def diagnose(
    client: OpenRGBClient,
    targets: Sequence[str] = DEFAULT_TARGETS,
) -> tuple[str, bool]:
    """Return a diagnostic report and whether every target fragment was found.

    ``targets`` are case-insensitive name fragments. The report always lists
    every device the server exposes so a missing target is obvious.
    """
    lines = ["[RGB] OpenRGB connected"]
    devices = client.get_devices()
    lines.append(f"[RGB] Device count: {len(devices)}")
    for device in devices:
        lines.append(format_device(device))
        lines.append("")

    lowered = [fragment.lower() for fragment in targets]
    found = [
        device for device in devices
        if any(fragment in device.name.lower() for fragment in lowered)
    ]
    lines.append(f"[RGB] Target devices found: {len(found)}")
    for device in found:
        lines.append(
            f"[RGB] Target: {device.name} ({device.total_leds} LEDs, "
            f"modes={len(device.modes)}, zones={len(device.zones)})"
        )
    all_found = all(
        any(fragment in device.name.lower() for device in devices)
        for fragment in lowered
    )
    return "\n".join(lines), all_found


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Show the devices and metadata exposed by an OpenRGB SDK server."
    )
    parser.add_argument("--host", default="127.0.0.1", help="OpenRGB SDK host")
    parser.add_argument("--port", type=int, default=6742, help="OpenRGB SDK port")
    parser.add_argument("--timeout", type=float, default=5.0, help="Socket timeout")
    args = parser.parse_args(argv)

    client = OpenRGBClient(
        host=args.host, port=args.port, timeout=args.timeout
    )
    if not client.connect():
        print(f"[RGB] Connect failed: {client.last_error}")
        return 1
    try:
        report, all_found = diagnose(client)
        print(report)
        return 0 if all_found else 2
    finally:
        client.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())