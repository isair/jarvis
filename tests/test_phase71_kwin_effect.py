"""Phase 71: headless renderer -> shared memory -> KWin effect handoff.

The KWin effect itself cannot be loaded in this container (no KWin session),
but the renderer half of the architecture is verified here: the original
ReaktorCoreWidget renders into a per-sequence frame, the header exposes the
screen/core geometry and fade, and the backend controls the lifecycle.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from PyQt6.QtGui import QImage

from desktop_app import voice_hud_shared
from desktop_app.voice_hud_effect_backend import KWinEffectOverlay


def _wait(predicate, timeout: float = 6.0):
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


def test_renderer_publishes_lifecycle_and_no_rectangular_background():
    overlay = KWinEffectOverlay(size_percent=65)
    try:
        assert overlay.configure(None, "plasma_violet", 65), overlay.last_error
        assert overlay.set_state("LISTENING")

        header = _wait(lambda h: h["state"] == "LISTENING"
                       and h["visible"] == 1 and h["opacity"] > 0.99)
        assert header["theme"] == "plasma_violet"
        assert header["core_size"] > 0

        image = _read_frame(header)
        assert image.width() == header["width"]
        assert image.height() == header["height"]
        # The reactor is visible...
        assert image.pixelColor(image.width() // 2, image.height() // 2).alpha() > 0
        # ...and the frame is not an opaque full-rect background. The reactor
        # art has transparent/faint edges; a fillRect regression would make
        # the corners fully opaque.
        assert image.pixelColor(0, 0).alpha() < 255

        assert overlay.set_state("SPEAKING")
        speaking = _wait(lambda h: h["state"] == "SPEAKING" and h["visible"] == 1)
        assert _read_frame(speaking) is not None

        assert overlay.set_state("HIDDEN")
        hidden = _wait(lambda h: h["visible"] == 0 and h["opacity"] == 0.0)
        assert hidden["state"] in ("HIDDEN", "ERROR")
    finally:
        overlay.shutdown()
        assert not overlay.is_alive


def test_configure_updates_theme_and_size_and_starts_hidden():
    overlay = KWinEffectOverlay(size_percent=65)
    try:
        assert overlay.configure(None, "classic_amber", 65), overlay.last_error
        header = _wait(lambda h: h["visible"] == 0 and h["state"] == "HIDDEN")
        assert header["theme"] == "classic_amber"
        assert header["core_size"] > 0

        # Reconfigure while hidden: the renderer must reset to a clean hidden
        # header and apply the new theme/size.
        assert overlay.configure(None, "frost_ice", 50), overlay.last_error
        header = _wait(lambda h: h["theme"] == "frost_ice"
                       and h["core_size"] < 520 and h["visible"] == 0)
        assert header["core_size"] > 0
    finally:
        overlay.shutdown()


def test_effect_source_uses_native_effect_and_shared_handoff():
    root = Path(__file__).resolve().parents[1]
    effect = (root / "kwin" / "jarvis_reactor" / "jarvis_reactor_effect.cpp").read_text()
    assert "KWin::Effect" in effect
    assert "paintScreen" in effect
    assert "jarvis-reactor" in effect or "jarvis_reactor" in effect
    renderer = (root / "src" / "desktop_app" / "voice_hud_renderer.py").read_text()
    assert "ReaktorCoreWidget" in renderer
    assert "QT_QPA_PLATFORM" in renderer
    assert "offscreen" in renderer

# -- Phase 72: real desktop output metadata -------------------------------


from desktop_app import voice_hud_output


class _FakeQScreen:
    """Stand-in for a real QScreen from the main desktop process."""

    def __init__(self, name: str, width: int, height: int, dpr: float = 1.0,
                 x: int = 0, y: int = 0):
        from PyQt6.QtCore import QRect

        self._name = name
        self._geometry = QRect(x, y, width, height)
        self._dpr = float(dpr)

    def name(self):
        return self._name

    def geometry(self):
        return self._geometry

    def devicePixelRatio(self):
        return self._dpr


def test_offscreen_virtual_screen_is_never_published_as_desktop_dimensions():
    overlay = KWinEffectOverlay(size_percent=65)
    try:
        assert overlay.configure(None, "classic_amber", 65), overlay.last_error
        header = _wait(lambda h: h["visible"] == 0 and h["state"] == "HIDDEN")
        # No real output metadata was supplied. The offscreen Qt screen is a
        # virtual screen; it must never be published as a real desktop output.
        assert header["screen"] is None
        assert not (header["screen"] and header["screen_width"] == 800
                    and header["screen_height"] == 800)
    finally:
        overlay.shutdown()


def test_real_output_metadata_is_published_and_listening_is_visible():
    metadata = voice_hud_output.OutputMetadata(
        name="HDMI-A-2", pixel_width=1920, pixel_height=1080, dpr=1.0,
        logical_width=1920, logical_height=1080,
    )
    overlay = KWinEffectOverlay(size_percent=65)
    try:
        assert overlay.configure("HDMI-A-2", "classic_amber", 65,
                                 output_metadata=metadata), overlay.last_error
        header = _wait(lambda h: h["visible"] == 0 and h["screen"] == "HDMI-A-2")
        assert header["screen"] == "HDMI-A-2"
        assert header["screen_width"] == 1920
        assert header["screen_height"] == 1080
        assert header["logical_width"] == 1920
        assert header["logical_height"] == 1080
        assert header["dpr"] == 1.0

        assert overlay.set_state("LISTENING")
        listening = _wait(lambda h: h["visible"] == 1 and h["state"] == "LISTENING"
                          and h["opacity"] > 0.99)
        assert listening["screen"] == "HDMI-A-2"
        assert listening["screen_width"] == 1920
        assert listening["screen_height"] == 1080
        assert listening["core_size"] > 0
        assert 0 <= listening["core_x"] < 1920
        assert 0 <= listening["core_y"] < 1080

        assert overlay.set_state("HIDDEN")
        hidden = _wait(lambda h: h["visible"] == 0 and h["opacity"] == 0.0)
        assert hidden["screen"] == "HDMI-A-2"
    finally:
        overlay.shutdown()


def test_scaled_output_metadata_publishes_pixel_dimensions():
    metadata = voice_hud_output.OutputMetadata(
        name="DP-1", pixel_width=3840, pixel_height=2160, dpr=2.0,
        logical_width=1920, logical_height=1080,
    )
    overlay = KWinEffectOverlay(size_percent=65)
    try:
        assert overlay.configure("DP-1", "classic_amber", 65,
                                 output_metadata=metadata), overlay.last_error
        header = _wait(lambda h: h["visible"] == 0 and h["screen"] == "DP-1")
        assert header["screen"] == "DP-1"
        assert header["screen_width"] == 3840
        assert header["screen_height"] == 2160
        assert header["dpr"] == 2.0
        assert header["logical_width"] == 1920
        assert header["logical_height"] == 1080
    finally:
        overlay.shutdown()


def test_output_metadata_resolver_uses_real_screen_and_not_offscreen():
    real = _FakeQScreen("HDMI-A-2", 1920, 1080, 1.0)
    meta = voice_hud_output.output_metadata_for_screen(real)
    assert meta is not None
    assert meta.name == "HDMI-A-2"
    assert (meta.pixel_width, meta.pixel_height) == (1920, 1080)
    header = meta.as_header()
    assert header["screen"] == "HDMI-A-2"
    assert header["screen_width"] == 1920
    assert header["screen_height"] == 1080

    # An empty screen name (the offscreen virtual screen) is not accepted.
    virtual = _FakeQScreen("", 800, 800, 1.0)
    assert voice_hud_output.output_metadata_for_screen(virtual) is None
    assert voice_hud_output.metadata_from_mapping(
        {"screen": "", "screen_width": 800, "screen_height": 800}) is None


def test_configure_output_metadata_reaches_renderer_and_header():
    metadata = voice_hud_output.OutputMetadata(
        name="HDMI-A-2", pixel_width=1920, pixel_height=1080, dpr=1.0,
        logical_width=1920, logical_height=1080,
    )
    overlay = KWinEffectOverlay(size_percent=65)
    try:
        assert overlay.configure("HDMI-A-2", "classic_amber", 65,
                                 output_metadata=metadata), overlay.last_error
        header = _wait(lambda h: h["visible"] == 0 and h["screen"] == "HDMI-A-2")
        assert header["screen"] == "HDMI-A-2"
        assert header["screen_width"] == 1920
        assert header["screen_height"] == 1080
        # Reconfigure to a different output: the header follows the new one.
        second = voice_hud_output.OutputMetadata(
            name="DP-1", pixel_width=2560, pixel_height=1440, dpr=1.0,
            logical_width=2560, logical_height=1440,
        )
        assert overlay.configure("DP-1", "classic_amber", 65,
                                 output_metadata=second), overlay.last_error
        header = _wait(lambda h: h["screen"] == "DP-1")
        assert header["screen_width"] == 2560
        assert header["screen_height"] == 1440
    finally:
        overlay.shutdown()


def test_kwin_effect_source_accepts_matching_output_and_rejects_mismatch():
    root = Path(__file__).resolve().parents[1]
    effect = (root / "kwin" / "jarvis_reactor" / "jarvis_reactor_effect.cpp").read_text()
    # Strict output-name validation remains: an empty/wrong screen name is
    # rejected so the effect never draws on the wrong monitor.
    assert 'screenName.isEmpty()' in effect
    assert 'screen->name() != screenName' in effect
    # Dimensions are compared in physical pixel space via pixelSize().
    assert "screen->pixelSize().width()" in effect
    assert "screen->pixelSize().height()" in effect
    assert "screen_width" in effect and "screen_height" in effect
    assert "physicalSize()" in effect  # only in a comment, not comparison
    # Ensure the dimension comparison no longer uses physicalSize().
    assert "screen->physicalSize().width()" not in effect
    assert "screen->physicalSize().height()" not in effect


def test_kwin_68_uses_gles_shader_with_desktop_gl_fallback():
    root = Path(__file__).resolve().parents[1]
    effect = (root / "kwin" / "jarvis_reactor" / "jarvis_reactor_effect.cpp").read_text()
    # Plasma 6.8 dropped desktop OpenGL and uses OpenGL ES. The shader must
    # compile as GLSL ES 3.00 there, while still supporting desktop GL 3.3+.
    assert "#version 300 es" in effect
    assert "precision mediump float;" in effect
    assert "epoxy_is_desktop_gl()" in effect
    assert "#version 330 core" in effect
    # The ES fragment shader must not rely on desktop-only precision defaults.
    es_fragment = effect.split("#version 300 es")[-1]
    assert "precision mediump float;" in es_fragment.split("void main()", 1)[0]


def test_effect_restores_render_target_framebuffer_and_core_size():
    root = Path(__file__).resolve().parents[1]
    effect = (root / "kwin" / "jarvis_reactor" / "jarvis_reactor_effect.cpp").read_text()
    # Drawing must restore the render target framebuffer; binding 0 and leaving
    # it bound can make KWin discard the effect draw on 6.8.
    assert "GLFramebuffer::pushFramebuffer" in effect
    assert "GLFramebuffer::popFramebuffer" in effect
    assert "struct RestoreFramebuffer" in effect
    assert "glBindFramebuffer(GL_FRAMEBUFFER, 0)" not in effect
    # core_size may be absent from a header; fall back to the frame width.
    assert 'header.value(QStringLiteral("core_size")).toInt()' in effect
    assert "const int rectSize = coreSize > 0 ? coreSize : frameWidth;" in effect
    assert "core_size missing" in effect


def test_effect_diagnostics_cover_rejection_reasons():
    root = Path(__file__).resolve().parents[1]
    effect = (root / "kwin" / "jarvis_reactor" / "jarvis_reactor_effect.cpp").read_text()
    for key in (
        "init",
        "header",
        "frame-name",
        "frame-open",
        "frame-bytes",
        "frame-image",
        "visible",
        "opacity",
        "screen-null",
        "screen-name",
        "screen-mismatch",
        "dimension-mismatch",
        "texture",
        "quad",
        "uniforms",
        "draw",
        "paint-base",
        "shader",
        "compositing",
    ):
        assert f'logThrottled("{key}"' in effect, key
    assert "Q_LOGGING_CATEGORY(KWIN_REACTOR_DIAG" in effect


def test_effect_completes_texture_before_sampling():
    """KWin's GLTexture::upload() leaves texture parameters at their defaults.

    The default GL_TEXTURE_MIN_FILTER is GL_NEAREST_MIPMAP_LINEAR, but the
    reactor texture has no mipmaps. Sampling an incomplete texture returns
    opaque black, which is the reported black rectangle. The effect must set
    GL_NEAREST and CLAMP_TO_EDGE after binding the reactor texture and before
    drawing; otherwise every frame is a black square of the reactor size.
    """
    root = Path(__file__).resolve().parents[1]
    effect = (root / "kwin" / "jarvis_reactor" / "jarvis_reactor_effect.cpp").read_text()
    bind = effect.index("glBindTexture(GL_TEXTURE_2D, texture.texture())")
    min_filter = effect.index("GL_TEXTURE_MIN_FILTER", bind)
    nearest = effect.index("GL_NEAREST", min_filter)
    draw = effect.index("glDrawArrays", min_filter)
    assert bind < min_filter < nearest < draw
    assert "GL_TEXTURE_MAG_FILTER" in effect
    assert "GL_TEXTURE_WRAP_S" in effect and "GL_TEXTURE_WRAP_T" in effect
    assert "incomplete" in effect.lower()
    assert "mipmaps" in effect.lower()


def test_effect_reads_shared_frames_as_tight_premultiplied_argb():
    """The shared-memory frame is ARGB32_Premultiplied with a tight width*4 stride.

    The renderer writes that exact format and size, and the effect must decode it
    with the same format and stride. A different format or a padded stride would
    scramble the BGRA/RGBA bytes or shift rows, corrupting the reactor. The
    offline GL reproduction also checks the BGRA and RGBA8888 upload paths.
    """
    root = Path(__file__).resolve().parents[1]
    effect = (root / "kwin" / "jarvis_reactor" / "jarvis_reactor_effect.cpp").read_text()
    assert "QImage::Format::Format_ARGB32_Premultiplied" in effect
    assert "width * 4" in effect
    assert ".copy()" in effect
    renderer = (root / "src/desktop_app" / "voice_hud_renderer.py").read_text()
    assert "QImage.Format.Format_ARGB32_Premultiplied" in renderer
    shared = (root / "src/desktop_app" / "voice_hud_shared.py").read_text()
    assert 'HEADER_FORMAT = "ARGB32_Premultiplied"' in shared
    assert "image.width() * image.height() * 4" in shared
    assert "image.constBits().asstring(expected)" in shared
