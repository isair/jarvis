"""Tests for the read-only OpenRGB diagnostic output."""

from jarvis.rgb.diagnose import diagnose
from jarvis.rgb.openrgb_controller import (
    RGBDevice,
    RGBMode,
    RGBZone,
    RGBColor,
)


class FakeClient:
    def __init__(self, devices):
        self._devices = devices

    def get_devices(self):
        return self._devices


def _mode(index, name):
    return RGBMode(
        index=index,
        name=name,
        value=index,
        flags=0,
        speed_min=0,
        speed_max=100,
        brightness_min=0,
        brightness_max=100,
        colors_min=0,
        colors_max=0,
        speed=100,
        brightness=100,
        direction=0,
        color_mode=0,
    )


def _device(device_id, name, vendor, device_type, leds, zones, modes):
    return RGBDevice(
        id=device_id,
        name=name,
        type=device_type,
        vendor=vendor,
        leds_count=leds,
        zones=zones,
        modes=[_mode(index, name) for index, name in enumerate(modes)],
        colors=[],
        active_mode=0,
    )


def _keyboard():
    return _device(
        2,
        "HyperX Alloy Elite RGB",
        "HyperX",
        "keyboard",
        128,
        [
            RGBZone("Keyboard matrix", "linear", 0, 105, 106),
            RGBZone("RGB Strip linear", "linear", 106, 123, 18),
            RGBZone("Media Keys single", "single", 124, 127, 4),
        ],
        ["Direct", "Static", "Wave", "Breathing"],
    )


def _mouse():
    return _device(
        1,
        "Roccat Kone Aimo 16K",
        "ROCCAT",
        "mouse",
        11,
        [
            RGBZone("Scroll Wheel", "single", 0, 0, 1),
            RGBZone("Strip left", "linear", 1, 4, 4),
            RGBZone("Strip right", "linear", 5, 8, 4),
            RGBZone("Lower left", "single", 9, 9, 1),
            RGBZone("Lower right", "single", 10, 10, 1),
        ],
        ["Direct"],
    )


def _gpu():
    return _device(
        0,
        "Sapphire Radeon RX 470/480 Nitro+",
        "Sapphire",
        "gpu",
        1,
        [RGBZone("GPU Zone", "single", 0, 0, 1)],
        ["Sapphire Blue", "Static"],
    )


def test_diagnose_reports_metadata_and_targets():
    report, all_found = diagnose(FakeClient([_gpu(), _keyboard(), _mouse()]))

    assert all_found is True
    assert "[RGB] Device count: 3" in report
    assert "[RGB] Manufacturer: HyperX" in report
    assert "[RGB] Manufacturer: ROCCAT" in report
    assert "[RGB] Zones: Keyboard matrix (linear, 106 LEDs); RGB Strip linear (linear, 18 LEDs); Media Keys single (single, 4 LEDs)" in report
    assert "[RGB] LEDs: 128" in report
    assert "[RGB] Supported modes: Direct, Static, Wave, Breathing" in report
    assert "[RGB] Target devices found: 2" in report
    assert "[RGB] Target: HyperX Alloy Elite RGB (128 LEDs, modes=4, zones=3)" in report
    assert "[RGB] Target: Roccat Kone Aimo 16K (11 LEDs, modes=1, zones=5)" in report


def test_diagnose_reports_missing_targets():
    report, all_found = diagnose(FakeClient([_gpu()]))

    assert all_found is False
    assert "[RGB] Device count: 1" in report
    assert "[RGB] Target devices found: 0" in report
    assert "HyperX" not in report
    assert "Kone" not in report