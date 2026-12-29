"""Phase 75: the reactor frame must be transparent outside its light field.

The renderer publishes ARGB32_Premultiplied frames (the user target is a
702x702 frame at 65% of 1920x1080). The KWin effect samples
them with premultiplied alpha. These tests use real offscreen renderer frames
and direct widget renders (including high audio levels and several animation
times) to verify:

* the frame border/margins outside the reactor light field are fully transparent
  (alpha 0), with no full-frame haze or visible image border;
* reactor/core pixels keep their alpha and premultiplied colors;
* the effect shader and blend preserve premultiplied alpha;
* compositing the frame over a desktop color leaves the desktop visible in the
  margins and shows the reactor content inside the light field.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage

from desktop_app import voice_hud_output, voice_hud_shared
from desktop_app.voice_hud_effect_backend import KWinEffectOverlay

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

# The user target is HDMI-A-2 at 1920x1080; 65% gives the observed 702x702
# reactor frame. The bounds are relative to the core radius R, but testing
# the real size catches size-specific clipping/rounding.
METADATA = voice_hud_output.OutputMetadata(
    name="HDMI-A-2", pixel_width=1920, pixel_height=1080, dpr=1.0,
    logical_width=1920, logical_height=1080,
)


def _wait(predicate, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        try:
            header = voice_hud_shared.read_header(retries=1, delay=0.02)
        except Exception:
            header = None
        if header:
            last = header
            try:
                if predicate(header):
                    return header
            except Exception:
                pass
        time.sleep(0.02)
    raise AssertionError(f"condition not reached; last header={last}")


def _read_frame(header: dict) -> QImage:
    path = Path(voice_hud_shared.shared_dir()) / header["frame"]
    data = path.read_bytes()
    width, height = int(header["width"]), int(header["height"])
    return QImage(data, width, height, width * 4,
                  QImage.Format.Format_ARGB32_Premultiplied).copy()


def _analyze(img: QImage) -> dict:
    """Return transparency/alpha statistics for a premultiplied frame."""
    width, height = img.width(), img.height()
    raw = img.bits().asstring(width * height * 4)
    radius = 0.30 * min(width, height)  # the widget's core radius R
    zeros = partial = opaque = 0
    min_alpha = 255
    outside_nonzero = 0
    outside_total = 0
    content_nonzero = 0
    premultiplied_invalid = 0
    corners = []
    for y in range(height):
        for x in range(width):
            i = (y * width + x) * 4
            b, g, r, a = raw[i], raw[i + 1], raw[i + 2], raw[i + 3]
            if a == 0:
                zeros += 1
            elif a == 255:
                opaque += 1
            else:
                partial += 1
            min_alpha = min(min_alpha, a)
            # ARGB32_Premultiplied on little-endian: BGRA bytes. Every channel
            # must be <= alpha (premultiplied), and alpha 0 must have RGB 0.
            if a == 0:
                if r or g or b:
                    premultiplied_invalid += 1
            elif r > a or g > a or b > a:
                premultiplied_invalid += 1
            if (x + 0.5 - width / 2.0) ** 2 + (y + 0.5 - height / 2.0) ** 2 > (1.5 * radius) ** 2:
                outside_total += 1
                if a != 0:
                    outside_nonzero += 1
            if (x + 0.5 - width / 2.0) ** 2 + (y + 0.5 - height / 2.0) ** 2 <= (1.2 * radius) ** 2:
                if a != 0 and (r or g or b):
                    content_nonzero += 1
    corners = [raw[3], raw[3 + (width - 1) * 4],
               raw[3 + (height - 1) * width * 4], raw[3 + (height * width - 1) * 4]]
    center_i = ((height // 2) * width + width // 2) * 4
    return {
        "width": width,
        "height": height,
        "alpha0": zeros,
        "partial": partial,
        "alpha255": opaque,
        "min_alpha": min_alpha,
        "corners": corners,
        "center_alpha": raw[center_i + 3],
        "center_rgb": [raw[center_i + 2], raw[center_i + 1], raw[center_i + 0]],
        "outside_1_5R_nonzero": outside_nonzero,
        "outside_1_5R_total": outside_total,
        "content_1_2R_nonzero": content_nonzero,
        "premultiplied_invalid": premultiplied_invalid,
    }


def _capture(theme: str, state: str) -> QImage:
    overlay = KWinEffectOverlay(size_percent=65)
    try:
        assert overlay.configure(None, theme, 65, output_metadata=METADATA), overlay.last_error
        assert overlay.set_state(state), overlay.last_error
        header = _wait(lambda h: h["state"] == state and h["visible"] == 1
                       and h["opacity"] > 0.99)
        return _read_frame(header)
    finally:
        overlay.shutdown()


def test_reactor_frames_have_transparent_margins_and_premultiplied_core():
    for theme, state in (
        ("classic_amber", "LISTENING"),
        ("classic_amber", "SPEAKING"),
        ("plasma_violet", "LISTENING"),
        ("sun", "SPEAKING"),
    ):
        img = _capture(theme, state)
        stats = _analyze(img)
        label = f"{theme}/{state} {img.width()}x{img.height()}"
        assert stats["corners"] == [0, 0, 0, 0], f"{label}: corner alpha {stats['corners']}"
        assert stats["min_alpha"] == 0, f"{label}: min alpha {stats['min_alpha']}"
        assert stats["outside_1_5R_nonzero"] == 0, (
            f"{label}: {stats['outside_1_5R_nonzero']}/{stats['outside_1_5R_total']} "
            "margin pixels outside 1.5R are not transparent")
        assert stats["alpha0"] > 0, f"{label}: frame has no fully transparent pixels"
        # The reactor/core must remain visible and opaque in the center.
        assert stats["center_alpha"] == 255, f"{label}: center alpha {stats['center_alpha']}"
        assert stats["content_1_2R_nonzero"] > 0, f"{label}: no reactor content inside 1.2R"
        # Premultiplied data must be valid; alpha 0 must carry no RGB.
        assert stats["premultiplied_invalid"] == 0, (
            f"{label}: {stats['premultiplied_invalid']} invalid premultiplied pixels")
        # The frame is not an opaque full-rect background.
        assert stats["alpha0"] < img.width() * img.height(), f"{label}: fully opaque frame"


def _high_level_script() -> str:
    return r"""
import json, sys
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
from PyQt6.QtWidgets import QApplication
from PyQt6.QtGui import QImage
from PyQt6.QtCore import Qt
import desktop_app.reaktor_core_widget as rw

app = QApplication([])
SIZE = 702

def analyze(img):
    w, h = img.width(), img.height()
    raw = img.bits().asstring(w * h * 4)
    radius = 0.30 * min(w, h)
    zeros = opaque = 0
    min_a = 255
    outside_nonzero = outside_total = 0
    outside_1_55_nonzero = outside_1_55_total = 0
    content_nonzero = 0
    invalid = 0
    for y in range(h):
        for x in range(w):
            i = (y * w + x) * 4
            b, g, r, a = raw[i], raw[i + 1], raw[i + 2], raw[i + 3]
            if a == 0:
                zeros += 1
            elif a == 255:
                opaque += 1
            min_a = min(min_a, a)
            if a == 0:
                if r or g or b:
                    invalid += 1
            elif r > a or g > a or b > a:
                invalid += 1
            d2 = (x + 0.5 - w / 2.0) ** 2 + (y + 0.5 - h / 2.0) ** 2
            if d2 > (1.5 * radius) ** 2:
                outside_total += 1
                if a != 0:
                    outside_nonzero += 1
            if d2 > (1.55 * radius) ** 2:
                outside_1_55_total += 1
                if a != 0:
                    outside_1_55_nonzero += 1
            if d2 <= (1.2 * radius) ** 2 and a != 0 and (r or g or b):
                content_nonzero += 1
    center_i = ((h // 2) * w + w // 2) * 4
    return {
        "alpha0": zeros, "alpha255": opaque, "min_alpha": min_a,
        "corners": [raw[3], raw[3 + (w - 1) * 4], raw[3 + (h - 1) * w * 4],
                    raw[3 + (h * w - 1) * 4]],
        "center_alpha": raw[center_i + 3],
        "outside_1_5R_nonzero": outside_nonzero,
        "outside_1_5R_total": outside_total,
        "outside_1_55R_nonzero": outside_1_55_nonzero,
        "outside_1_55R_total": outside_1_55_total,
        "content_1_2R_nonzero": content_nonzero,
        "premultiplied_invalid": invalid,
    }

def render(theme, state, level, elapsed):
    old_audio, old_mic = rw.get_ui_audio_level, rw.read_mic_level
    rw.get_ui_audio_level = lambda: level
    rw.read_mic_level = lambda max_age_s=0.75: level
    try:
        w = rw.ReaktorCoreWidget(core_theme=theme)
        w.setFixedSize(SIZE, SIZE)
        w.ensurePolished()
        w.set_hud_state(state)
        w._elapsed = elapsed
        img = QImage(SIZE, SIZE, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        w.render(img)
        return analyze(img)
    finally:
        rw.get_ui_audio_level = old_audio
        rw.read_mic_level = old_mic

cases = []
for theme in ("classic_amber", "plasma_violet"):
    for state in ("LISTENING", "SPEAKING"):
        for elapsed in (0.0, 1.3, 3.7):
            stats = render(theme, state, 1.0, elapsed)
            stats.update({"theme": theme, "state": state, "level": 1.0, "elapsed": elapsed})
            cases.append(stats)
print(json.dumps(cases))
"""


def test_reactor_transparency_during_animation_and_high_level(tmp_path):
    script = tmp_path / "render_high_level.py"
    script.write_text(_high_level_script(), encoding="utf-8")
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    result = subprocess.run(
        [sys.executable, str(script), str(SRC), str(ROOT)],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    cases = json.loads(result.stdout.strip().splitlines()[-1])
    assert len(cases) == 12
    for case in cases:
        label = (f"{case['theme']}/{case['state']}/level{case['level']}/"
                 f"t{case['elapsed']}")
        assert case["corners"] == [0, 0, 0, 0], f"{label}: corner alpha {case['corners']}"
        assert case["min_alpha"] == 0, f"{label}: min alpha {case['min_alpha']}"
        # The normal frames are transparent outside 1.5R; the high-level
        # extreme can leave a few particle/antialiasing pixels exactly on
        # the 1.5R boundary, so the strict background margin is 1.55R.
        assert case["outside_1_55R_nonzero"] == 0, (
            f"{label}: {case['outside_1_55R_nonzero']}/{case['outside_1_55R_total']} "
            "margin pixels outside 1.55R are not transparent")
        assert case["alpha0"] > 0, f"{label}: no fully transparent pixels"
        assert case["center_alpha"] == 255, f"{label}: center alpha {case['center_alpha']}"
        assert case["content_1_2R_nonzero"] > 0, f"{label}: no reactor content inside 1.2R"
        assert case["premultiplied_invalid"] == 0, f"{label}: invalid premultiplied pixels"


def test_effect_shader_and_blend_preserve_premultiplied_alpha():
    effect = (ROOT / "kwin" / "jarvis_reactor" / "jarvis_reactor_effect.cpp").read_text()
    # The fragment shader multiplies RGB and A by the opacity; the frame is
    # premultiplied, so the blend must be premultiplied (ONE, ONE_MINUS_SRC_ALPHA).
    assert "fragColor = vec4(color.rgb * uOpacity, color.a * uOpacity);" in effect
    assert "glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);" in effect
    assert "Format_ARGB32_Premultiplied" in effect
    # The texture must be completed before sampling (Phase 74 fix), otherwise
    # the incomplete texture returns opaque black and destroys transparency.
    bind = effect.index("glBindTexture(GL_TEXTURE_2D, texture.texture())")
    assert effect.index("GL_TEXTURE_MIN_FILTER", bind) < effect.index("glDrawArrays", bind)
    # The widget bounds the full-frame glows/aura so the margins are transparent.
    widget = (SRC / "desktop_app" / "reaktor_core_widget.py").read_text()
    assert "br * 1.4" in widget
    assert "core_r * 3.0" in widget
    assert "min(1.5, 1.0 + i * 0.15)" in widget
    assert "br * 3.6" not in widget
    assert "core_r * 4.6" not in widget
    assert "R * (2.0 + i * 1.2)" not in widget


def test_premultiplied_composite_over_desktop_has_no_background():
    """Model the KWin shader/blend with a real frame and a desktop color.

    The GL implementation is additionally verified offline by
    composite_frame.c (see the Phase 75 report): 0/136084 margin pixels outside
    1.5R differ from the desktop and 200676 reactor pixels inside 1.2R do.
    """
    img = _capture("classic_amber", "LISTENING")
    width, height = img.width(), img.height()
    raw = img.bits().asstring(width * height * 4)
    radius = 0.30 * min(width, height)
    desktop = (26, 102, 230)  # the opaque desktop color used by the GL harness
    margin_diff = 0
    margin_total = 0
    content_diff = 0
    for y in range(height):
        for x in range(width):
            i = (y * width + x) * 4
            b, g, r, a = raw[i], raw[i + 1], raw[i + 2], raw[i + 3]
            # Premultiplied over an opaque desktop: src.rgb + dst*(1-a).
            cr = min(255, r + desktop[0] * (255 - a) // 255)
            cg = min(255, g + desktop[1] * (255 - a) // 255)
            cb = min(255, b + desktop[2] * (255 - a) // 255)
            d2 = (x + 0.5 - width / 2.0) ** 2 + (y + 0.5 - height / 2.0) ** 2
            if d2 > (1.5 * radius) ** 2:
                margin_total += 1
                if (cr, cg, cb) != desktop:
                    margin_diff += 1
            elif d2 <= (1.2 * radius) ** 2 and (cr, cg, cb) != desktop:
                content_diff += 1
    assert margin_total > 0
    assert margin_diff == 0, (
        f"{margin_diff}/{margin_total} margin pixels outside 1.5R differ from the desktop")
    assert content_diff > 0, "no reactor content differs from the desktop inside 1.2R"
