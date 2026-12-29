import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from desktop_app.voice_hud_output import OutputMetadata
from desktop_app.voice_hud_renderer import VoiceHUDRenderer


def _renderer(qapp, display_mode="always_large", small_position="bottom_right", dpr=1.0,
              width=1920, height=1080):
    meta = OutputMetadata(name="HDMI-A-2", pixel_width=width, pixel_height=height, dpr=dpr)
    r = VoiceHUDRenderer(size_percent=65, theme="classic_amber", output_metadata=meta,
                         display_mode=display_mode, small_position=small_position)
    r._compute_layout(None)
    r._ensure_core()
    return r


def test_always_large_centers_full_size(qapp):
    r = _renderer(qapp, "always_large")
    assert r._target_geometry() == ((1920 - r._base_core_size) // 2,
                                    (1080 - r._base_core_size) // 2,
                                    r._base_core_size)


def test_always_small_bottom_right(qapp):
    r = _renderer(qapp, "always_small", "bottom_right")
    x, y, size = r._target_geometry()
    assert size == max(128, int(round(r._base_core_size * 0.35)))
    assert x == 1920 - 96 - size
    assert y == 1080 - 96 - size


def test_always_small_bottom_left(qapp):
    r = _renderer(qapp, "always_small", "bottom_left")
    x, y, size = r._target_geometry()
    assert x == 96
    assert y == 1080 - 96 - size


def test_small_while_thinking_only_when_processing(qapp):
    r = _renderer(qapp, "small_while_thinking", "bottom_right")
    r._state = "LISTENING"
    x, y, size = r._target_geometry()
    assert size == r._base_core_size
    r._state = "PROCESSING"
    x, y, size = r._target_geometry()
    assert size == max(128, int(round(r._base_core_size * 0.35)))


def test_dpr_and_small_screen_bounds(qapp):
    r = _renderer(qapp, "always_small", "bottom_right", dpr=2.0, width=1280, height=720)
    x, y, size = r._target_geometry()
    assert size >= 128
    assert x >= 0 and y >= 0
    assert x + size <= 1280 and y + size <= 720


def test_config_defaults():
    from jarvis.config import get_default_config

    cfg = get_default_config()
    assert cfg["jarvis_display_mode"] == "always_large"
    assert cfg["small_jarvis_position"] == "bottom_right"


def test_renderer_animation_updates_geometry(qapp):
    r = _renderer(qapp, "always_large")
    r._display_mode = "always_small"
    r._tick()
    assert r._animating is True
    # Force completion.
    r._anim_start = r._last_tick - 1.0
    r._tick()
    x, y, size = r._target_geometry()
    assert (r._core_x, r._core_y, r._core_size) == (x, y, size)
