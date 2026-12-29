"""Reaktor-style energy core inspired by FreeJarvis V3 (PolyForm Noncommercial).

Implemented independently in PyQt6. Visual structure mirrors the reference
reactor theme: layered rings, 10 outer coils driven by audio level, three
counter-rotating middle arcs, 24 inner segments, orbiting sparks and a
bright core. Colors derive from the configured Jarvis core color.
"""

from __future__ import annotations

import math
import random
import time

from PyQt6.QtCore import Qt, QTimer, QRectF, QPointF
from PyQt6.QtGui import QColor, QPen, QPainter, QRadialGradient, QPixmap
from PyQt6.QtWidgets import QWidget

from jarvis.activity import JarvisState, get_jarvis_state
from jarvis.core_themes import resolve_core_theme as _resolve_core_theme
from jarvis.mic_level import read_mic_level

TAU = math.pi * 2

# Bumped when the aura geometry changes so cached pixmaps cannot reuse the
# old full-frame radii after a bounds fix.
_AURAS_VERSION = 2

_UI_AUDIO_LEVEL: float = 0.0


def set_ui_audio_level(level: float) -> None:
    """Set the current TTS audio level for UI visualization."""
    global _UI_AUDIO_LEVEL
    _UI_AUDIO_LEVEL = max(0.0, min(1.0, float(level)))


def get_ui_audio_level() -> float:
    return _UI_AUDIO_LEVEL


# Map core theme keys to render styles
_STYLE_MAP = {
    "classic_amber": "reactor",
    "arc_reactor": "arc",
    "plasma_violet": "plasma",
    "emerald_pulse": "crystal",
    "crimson_core": "crimson",
    "frost_ice": "frost",
    "golden_sun": "sun",
    "neon_magenta": "neural",
    "void_purple": "void",
    "solar_flare": "lightning",
}


class ReaktorCoreWidget(QWidget):
    def __init__(self, parent=None, theme=None, accent=None, core_theme=None,
                 core_color: str = "#f87171", **kwargs):
        super().__init__(parent)
        self.setMinimumSize(320, 320)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setMouseTracking(True)
        self.setSizePolicy(self.sizePolicy().Policy.Expanding,
                           self.sizePolicy().Policy.Expanding)
        self._core_theme_name = _resolve_core_theme(core_theme) if core_theme else "classic_amber"
        from jarvis.core_themes import core_hex as _core_hex
        self._core_color = _core_hex(self._core_theme_name)
        self._accent = accent or self._core_color
        self._render_style = _STYLE_MAP.get(self._core_theme_name, "reactor")
        self._state = JarvisState.IDLE
        # HUD-only override: the Energy Core screen keeps using the global
        # JarvisState. The overlay process sets this while a PTT turn is
        # active so the core renders the voice lifecycle without changing the
        # global state source.
        self._hud_state_override = None
        self._elapsed = 0.0
        self._last = time.monotonic()
        # Smoothed audio level used by every draw path. Raw microphone/TTS
        # levels are low-pass filtered here so rings, coils and the core react
        # without abrupt jumps. Both names are kept for compatibility.
        self._audio_level = 0.0
        self._target_audio_level = 0.0
        self._smoothed_audio_level = 0.0
        self._audio_level_tau = 0.10
        self._a1 = 0.0
        self._a2 = 0.0
        self._a3 = 0.0
        self._sparks = []
        random.seed(42)
        for _ in range(42):
            self._sparks.append({
                "a": random.random() * TAU,
                "r": 0.3 + random.random() * 1.1,
                "v": 0.1 + random.random() * 0.4,
                "p": random.random() * TAU,
            })
        self._hovered = False
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        # Desktop integration: fade-in/fade-out envelope (0..1). The original
        # render path is untouched; opacity is applied on the widget surface
        # so the reactor keeps its exact geometry, rings, coils, particles and
        # sparks. When no fade is requested the value stays 1.0.
        self._fade = 1.0
        self._fade_target = 1.0
        self._fade_speed = 6.0  # ~1/6 s to reach target at full speed
        self._enable_outer_glow = False
        self._edge_light = False
        self._fade_timer = QTimer(self)
        self._fade_timer.setInterval(16)
        self._fade_timer.timeout.connect(self._tick_fade)
        # Only run while a fade is in progress; start/stop is driven by
        # set_visibility_opacity to avoid a permanent idle timer.
        self._fade_timer.stop()

    def _tick(self):
        now = time.monotonic()
        dt = max(0.0, min(0.05, now - self._last))
        self._last = now
        self._elapsed += dt
        effective = self._hud_state_override
        try:
            global_state = get_jarvis_state().state
            if effective is not None:
                self._state = effective
            else:
                self._state = global_state
        except Exception:
            if effective is not None:
                self._state = effective
            else:
                pass
        state_for_flags = self._state
        is_thinking = (state_for_flags == JarvisState.THINKING)
        is_speaking = (state_for_flags == JarvisState.SPEAKING)
        is_listening = (state_for_flags == JarvisState.LISTENING)

        # Raw target level: real TTS output while speaking, real mic level
        # while listening, and a calm baseline otherwise.
        if is_speaking:
            try:
                raw_target = float(get_ui_audio_level())
            except Exception:
                raw_target = 0.0
        elif is_listening:
            raw_target = 0.0
            try:
                ml = read_mic_level(max_age_s=0.75)
                if ml is not None:
                    raw_target = float(ml)
            except Exception:
                raw_target = 0.0
        else:
            raw_target = 0.03 * (0.5 + 0.5 * math.sin(self._elapsed * math.tau * 0.12))
        raw_target = max(0.0, min(1.0, raw_target))
        self._target_audio_level = raw_target
        self._audio_level_target = raw_target

        # Frame-rate independent exponential smoothing (delta-time based).
        tau = 0.06 if is_speaking else (0.10 if is_listening else 0.25)
        if dt > 0.0:
            alpha = 1.0 - math.exp(-dt / max(1e-4, tau))
            self._audio_level += (raw_target - self._audio_level) * alpha
            self._smoothed_audio_level = self._audio_level
        self._audio_level = max(0.0, min(1.0, self._audio_level))
        self._smoothed_audio_level = self._audio_level

        speed_think = 1.6 if is_thinking else (0.3 if is_speaking else 0.0)
        speed_speak = 0.5 if is_speaking else 0.0
        self._a1 += dt * (0.18 + speed_think + speed_speak * 0.3)
        self._a2 -= dt * (0.3 + speed_think * 1.3 + speed_speak * 0.5)
        self._a3 += dt * (0.9 + speed_think * 2.5 + self._audio_level * 2)
        # Phase 63: skip repaint work when the widget is not visible (window
        # hidden/minimised). The timer keeps running (cheap), the paint does
        # not. When shown again the next tick paints immediately.
        if not self.isVisible():
            return
        # The QTimer interval (33 ms) already paces the animation at ~30 fps.
        # The old extra `_last_paint >= 1/30s` gate made the effective rate
        # ~15 fps because 33 ms < 33.3 ms skipped every other tick
        # (Phase 63.1). Just request the repaint on every tick.
        self.update()

    def _style_params(self):
        """Return visual parameters for the current render style."""
        style = getattr(self, "_render_style", "reactor")
        # All cores based on the Classic Amber master geometry, with variant
        # accent colours and particle behaviours.
        params = {
            "reactor": {"bg": "#06222d", "rings": 5, "particles": 24, "speed": 1.0,
                        "energy": "amber", "inward": False, "layers": 5},
            "arc": {"bg": "#031018", "rings": 6, "particles": 30, "speed": 1.25,
                    "energy": "lightning", "inward": False, "layers": 5},
            "plasma": {"bg": "#0a0510", "rings": 4, "particles": 36, "speed": 0.75,
                       "energy": "plasma", "inward": False, "layers": 4},
            "crystal": {"bg": "#05100a", "rings": 7, "particles": 20, "speed": 1.05,
                        "energy": "flow", "inward": False, "layers": 6},
            "crimson": {"bg": "#1a0505", "rings": 5, "particles": 32, "speed": 1.35,
                        "energy": "sparks", "inward": False, "layers": 4},
            "frost": {"bg": "#05101a", "rings": 8, "particles": 18, "speed": 0.85,
                      "energy": "crystal", "inward": False, "layers": 6},
            "sun": {"bg": "#1a1005", "rings": 5, "particles": 26, "speed": 1.45,
                    "energy": "sun", "inward": False, "layers": 4},
            "neural": {"bg": "#050510", "rings": 6, "particles": 28, "speed": 0.95,
                       "energy": "pulse", "inward": False, "layers": 5},
            "void": {"bg": "#020205", "rings": 4, "particles": 40, "speed": 0.65,
                     "energy": "inward", "inward": True, "layers": 4},
            "lightning": {"bg": "#05051a", "rings": 6, "particles": 22, "speed": 1.55,
                          "energy": "lightning", "inward": False, "layers": 5},
        }
        return params.get(style, params["reactor"])
        c = QColor(self._core_color)
        c.setAlpha(alpha)
        return c

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2
        R = min(w, h) * 0.30
        # Apply the HUD fade envelope to every pixel, including the optional
        # glow/edge light. At opacity 1.0 this is identical to the original
        # render path; at 0..1 it fades the reactor art without changing it.
        painter.setOpacity(self._fade)
        # Desktop integration: no rectangular background. The widget surface
        # is translucent (WA_TranslucentBackground) and only the reactor art
        # is painted. A subtle theme-matching outer glow / edge light is
        # drawn outside the core geometry when enabled.
        if self._enable_outer_glow or self._edge_light:
            from PyQt6.QtGui import QRadialGradient, QColor

            glow_color = QColor(self._core_color)
            glow_color.setAlpha(28 if self._enable_outer_glow else 0)
            outer = QRadialGradient(cx, cy, R * 4.2)
            outer.setColorAt(0.0, glow_color)
            glow_color2 = QColor(self._core_color)
            glow_color2.setAlpha(0)
            outer.setColorAt(1.0, glow_color2)
            if self._enable_outer_glow:
                painter.setOpacity(self._fade)
                painter.setOpacity(0.55)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(outer)
                painter.drawEllipse(QPointF(cx, cy), R * 4.2, R * 4.2)
            if self._edge_light:
                # Very subtle edge light: a thin arc just outside the rings.
                from PyQt6.QtGui import QPen

                painter.setOpacity(self._fade)
                painter.setOpacity(0.18)
                pen = QPen(QColor(self._core_color))
                pen.setWidthF(max(1.0, min(w, h) * 0.004))
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(cx, cy), R * 1.22, R * 1.22)
            # Restore the fade envelope before the reactor art.
            painter.setOpacity(self._fade)

        st = self._state
        is_thinking = (st == JarvisState.THINKING)
        is_speaking = (st == JarvisState.SPEAKING)
        is_listening = (st == JarvisState.LISTENING)
        # Use the smoothed, frame-rate independent audio level for all art.
        level = max(0.0, min(1.0, float(self._audio_level)))
        think = 1.0 if is_thinking else 0.0
        speak = 1.0 if is_speaking else 0.0
        listen = 1.0 if is_listening else 0.0
        pulse = 1.0 + 0.03 * math.sin(self._elapsed * math.tau * 0.5)
        params = self._style_params()

        style = getattr(self, "_render_style", "reactor")
        draw_fn = getattr(self, f"draw_{style}", None)
        if draw_fn is None:
            draw_fn = self.draw_reactor
        draw_fn(painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params)

    def _core_qcolor(self, alpha=255):
        c = QColor(self._core_color)
        c.setAlpha(alpha)
        return c

    def draw_reactor(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        """Classic Amber: Premium master reactor (reference design)."""
        # paintEvent already created the QPainter and computed the state
        # values (level/think/speak/listen/pulse). Do not recreate the painter
        # or re-read the mic — this was a duplicate work per frame (Phase 63).
        st = self._state
        is_thinking = (st == JarvisState.THINKING)
        is_speaking = (st == JarvisState.SPEAKING)
        is_listening = (st == JarvisState.LISTENING)
        is_error = (st == JarvisState.IDLE and False)
        think = 1.0 if is_thinking else 0.0
        speak = 1.0 if is_speaking else 0.0
        listen = 1.0 if is_listening else 0.0
        pulse = 1.0 + 0.03 * math.sin(self._elapsed * math.tau * 0.5)

        params = self._style_params()
        bg_color = params["bg"]
        # background
        bg = QRadialGradient(cx, cy, max(w, h) * 0.75)
        bg.setColorAt(0, QColor(bg_color))
        bg.setColorAt(0.5, QColor("#030e14"))
        bg.setColorAt(1, QColor("#010406"))
        # No rectangular background: the widget surface is already
        # translucent (WA_TranslucentBackground) and the desktop shows
        # through. The reactor art is drawn on top of the desktop.
        self.draw_aura(painter, cx, cy, R, self._core_color, params.get("layers", 3))
        self.draw_depth_rings(painter, cx, cy, R, self._core_color, params.get("rings", 4), self._a1)
        self.draw_particles(painter, cx, cy, R, self._core_color, params.get("particles", 16), params.get("speed", 1.0), params.get("inward", False))

        br = R * pulse
        primary = self._core_qcolor(255)
        # lighter composite via global alpha manual
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        # core glow
        glow = QRadialGradient(cx, cy, br * 1.4)
        gc = QColor(self._core_color); gc.setAlpha(int((0.32 + level * 0.3) * 255))
        glow.setColorAt(0, gc)
        gc2 = QColor(self._core_color); gc2.setAlpha(0)
        glow.setColorAt(1, gc2)
        painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), br * 1.4, br * 1.4)

        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

        NS = 10
        on_color = (220, 250, 255)
        # outer ring coils
        for i in range(NS):
            a = self._a1 + i / NS * TAU
            seg_start = a + 0.05
            seg_end = a + TAU / NS - 0.05
            lit = 1.0 if (level * 1.25 > ((i * 3) % NS) / NS) else 0.0
            gl = 0.22 + 0.55 * lit + 0.15 * (math.sin(self._elapsed * 2 + i) ** 2)
            # arc r*1.0
            pen = QPen(QColor(60, 200, 255, int((0.1 + 0.16 * lit) * 255)), br * 0.17)
            painter.setPen(pen); painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawArc(QRectF(cx - br, cy - br, br * 2, br * 2),
                           int(seg_start * 180 / math.pi * 16), int((seg_end - seg_start) * 180 / math.pi * 16))
            # glow pass for coil
            pen_glow = QPen(QColor(*on_color, int(gl * 120)), 6)
            painter.setPen(pen_glow)
            painter.drawArc(QRectF(cx - br * 1.085, cy - br * 1.085, br * 2.17, br * 2.17),
                           int(seg_start * 180 / math.pi * 16), int((seg_end - seg_start) * 180 / math.pi * 16))
            pen2 = QPen(QColor(*on_color, int(gl * 255)), 2)
            painter.setPen(pen2)
            painter.drawArc(QRectF(cx - br * 1.085, cy - br * 1.085, br * 2.17, br * 2.17),
                           int(seg_start * 180 / math.pi * 16), int((seg_end - seg_start) * 180 / math.pi * 16))
            painter.drawArc(QRectF(cx - br * 0.915, cy - br * 0.915, br * 1.83, br * 1.83),
                           int(seg_start * 180 / math.pi * 16), int((seg_end - seg_start) * 180 / math.pi * 16))
            # connectors
            for e in (0.05, TAU / NS - 0.05):
                ang = a + e
                pen3 = QPen(QColor(*on_color, int(gl * 255)), 2)
                painter.setPen(pen3)
                painter.drawLine(
                    QPointF(cx + math.cos(ang) * br * 0.915, cy + math.sin(ang) * br * 0.915),
                    QPointF(cx + math.cos(ang) * br * 1.085, cy + math.sin(ang) * br * 1.085),
                )
            # inner lines
            for k in range(1, 5):
                aa = seg_start + k * (TAU / NS - 0.1) / 5
                pen4 = QPen(QColor(120, 225, 255, int((0.14 + 0.3 * lit) * 255)), 1)
                painter.setPen(pen4)
                painter.drawLine(
                    QPointF(cx + math.cos(aa) * br * 0.94, cy + math.sin(aa) * br * 0.94),
                    QPointF(cx + math.cos(aa) * br * 1.06, cy + math.sin(aa) * br * 1.06),
                )

        # soft ambient glow behind rings (bloom layer)
        bloom = QRadialGradient(cx, cy, br * 1.4)
        bc = QColor(self._core_color); bc.setAlpha(int((0.18 + level * 0.25) * 255))
        bloom.setColorAt(0, bc)
        bc2 = QColor(self._core_color); bc2.setAlpha(0)
        bloom.setColorAt(1, bc2)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        painter.setBrush(bloom); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), br * 1.4, br * 1.4)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

        # outer circle
        pen = QPen(QColor(120, 225, 255, int(0.22 * 255)), 1)
        painter.setPen(pen)
        painter.drawEllipse(QPointF(cx, cy), br * 1.2, br * 1.2)

        # tick marks
        for i in range(72):
            a = -self._a1 * 0.5 + i / 72 * TAU
            tick_len = 0.03 if (i % 6) else 0.07
            alpha = 0.25 if (i % 6) else 0.6
            pen = QPen(QColor(140, 230, 255, int(alpha * 255)), 1)
            painter.setPen(pen)
            painter.drawLine(
                QPointF(cx + math.cos(a) * br * 1.2, cy + math.sin(a) * br * 1.2),
                QPointF(cx + math.cos(a) * br * (1.2 + tick_len), cy + math.sin(a) * br * (1.2 + tick_len)),
            )

        # middle ring: 3 arcs counter-rotating
        for i in range(3):
            a = self._a2 + i * TAU / 3
            end_a = a + 1.5
            pen = QPen(QColor(70, 210, 255, int((0.3 + level * 0.3) * 255)), br * 0.05)
            painter.setPen(pen)
            painter.drawArc(QRectF(cx - br * 0.72, cy - br * 0.72, br * 1.44, br * 1.44),
                           int(a * 180 / math.pi * 16), int(1.5 * 180 / math.pi * 16))
            pen2 = QPen(QColor(220, 250, 255, int(0.8 * 255)), 1.5)
            painter.setPen(pen2)
            painter.drawArc(QRectF(cx - br * 0.72, cy - br * 0.72, br * 1.44, br * 1.44),
                           int(a * 180 / math.pi * 16), int(1.5 * 180 / math.pi * 16))
            # glow at end
            gx = cx + math.cos(end_a) * br * 0.72
            gy = cy + math.sin(end_a) * br * 0.72
            g = QRadialGradient(gx, gy, 12 + level * 10)
            gc = QColor(220, 250, 255, int(0.9 * 255))
            g.setColorAt(0, gc)
            gc2 = QColor(220, 250, 255, 0)
            g.setColorAt(1, gc2)
            painter.setBrush(g); painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(gx, gy), 12 + level * 10, 12 + level * 10)

        pen = QPen(QColor(120, 225, 255, int(0.3 * 255)), 1)
        painter.setPen(pen)
        painter.drawEllipse(QPointF(cx, cy), br * 0.6, br * 0.6)

        # inner ring: 24 segments
        for i in range(24):
            a = self._a3 + i / 24 * TAU
            if i % 4 == 3:
                continue
            alpha = 0.25 + level * 0.5 * (math.sin(self._elapsed * 10 + i) ** 2) + think * 0.2
            pen = QPen(QColor(150, 238, 255, int(alpha * 255)), br * 0.07)
            painter.setPen(pen)
            painter.drawArc(QRectF(cx - br * 0.47, cy - br * 0.47, br * 0.94, br * 0.94),
                           int(a * 180 / math.pi * 16), int((TAU / 24 - 0.05) * 180 / math.pi * 16))

        # spokes
        for i in range(6):
            a = self._a1 * 2 + i * TAU / 6
            pen = QPen(QColor(150, 238, 255, int((0.3 + level * 0.4) * 255)), 1.5)
            painter.setPen(pen)
            painter.drawLine(
                QPointF(cx + math.cos(a) * br * 0.26, cy + math.sin(a) * br * 0.26),
                QPointF(cx + math.cos(a) * br * 0.42, cy + math.sin(a) * br * 0.42),
            )

        # sparks
        spark_col = QColor(190, 245, 255)
        for q in self._sparks:
            rr = ((q["r"] + self._elapsed * q["v"] * (0.4 + level * 2)) % 1.1) + 0.25
            alpha = 0.5 * math.sin((rr - 0.25) / 1.1 * math.pi) * (0.4 + level)
            if alpha <= 0:
                continue
            sx = cx + math.cos(q["a"] + self._elapsed * 0.1) * br * rr
            sy = cy + math.sin(q["a"] + self._elapsed * 0.1) * br * rr
            # trail
            if "px" not in q:
                q["px"] = sx; q["py"] = sy
            tr = QPen(QColor(120, 220, 255, int(alpha * 80)), 1.5)
            painter.setPen(tr); painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawLine(QPointF(q["px"], q["py"]), QPointF(sx, sy))
            q["px"] = sx; q["py"] = sy
            sc = QColor(spark_col); sc.setAlpha(int(alpha * 255))
            painter.setBrush(sc); painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(sx, sy), 3.5, 3.5)

        # core
        core_r = br * (0.24 + level * 0.12 + 0.05 * (1 if speak > 0.5 else 0))
        core_glow = QRadialGradient(cx, cy, core_r * 3.0)
        gc = QColor(self._core_color); gc.setAlpha(int((0.75 + level * 0.25) * 255))
        core_glow.setColorAt(0, gc)
        gc2 = QColor(self._core_color); gc2.setAlpha(0)
        core_glow.setColorAt(1, gc2)
        painter.setBrush(core_glow); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), core_r * 3.0, core_r * 3.0)

        core_glow2 = QRadialGradient(cx, cy, core_r * 2)
        gc = QColor(235, 252, 255, 255)
        core_glow2.setColorAt(0, gc)
        gc2 = QColor(235, 252, 255, 0)
        core_glow2.setColorAt(1, gc2)
        painter.setBrush(core_glow2)
        painter.drawEllipse(QPointF(cx, cy), core_r * 2, core_r * 2)

        # layered core glow
        for scale, alpha in ((3.0, 60), (2.0, 110), (1.4, 170)):
            lg = QRadialGradient(cx, cy, core_r * scale)
            lc = QColor(255, 255, 255, alpha)
            lg.setColorAt(0, lc)
            lc2 = QColor(255, 255, 255, 0)
            lg.setColorAt(1, lc2)
            painter.setBrush(lg); painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(cx, cy), core_r * scale, core_r * scale)

        pen = QPen(QColor(255, 255, 255, int(0.9 * 255)), 2)
        painter.setPen(pen); painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), core_r, core_r)

        if listen > 0.3:
            pen = QPen(QColor(170, 240, 255, int(((listen - 0.3) * 0.4 + level * 0.5) * 255)), 1.5)
            painter.setPen(pen)
            painter.drawEllipse(QPointF(cx, cy), br * min(1.4, 1.36 + level * 0.2), br * min(1.4, 1.36 + level * 0.2))

        painter.setOpacity(1.0)



    def _draw_variant(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        """Master variant renderer: Classic Amber geometry + theme accents.

        Uses the same premium reactor structure as Classic Amber (concentric
        rings, coils, ticks, core glow, particles) but with theme-specific
        colours and energy effects so all ten cores form one design family.
        """
        # Background
        bg = QRadialGradient(cx, cy, max(w, h) * 0.75)
        bg.setColorAt(0, QColor(params["bg"]))
        bg.setColorAt(0.5, QColor("#030e14"))
        bg.setColorAt(1, QColor("#010406"))
        # No rectangular background: the widget surface is translucent.
        # Aura + depth rings + particles (shared helpers)
        self.draw_aura(painter, cx, cy, R, self._core_color, params.get("layers", 4))
        self.draw_depth_rings(painter, cx, cy, R, self._core_color, params.get("rings", 5), self._a1)
        self.draw_particles(painter, cx, cy, R, self._core_color,
                            params.get("particles", 24), params.get("speed", 1.0),
                            params.get("inward", False))

        br = R * pulse
        primary = self._core_qcolor(255)
        energy = params.get("energy", "amber")

        # Core glow (same layering as BASIC)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        glow = QRadialGradient(cx, cy, br * 1.4)
        gc = QColor(self._core_color); gc.setAlpha(int((0.32 + level * 0.3) * 255))
        glow.setColorAt(0, gc)
        gc2 = QColor(self._core_color); gc2.setAlpha(0)
        glow.setColorAt(1, gc2)
        painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), br * 1.4, br * 1.4)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

        # Outer coil ring (10 coils, theme-tinted)
        NS = 10
        for i in range(NS):
            a = self._a1 + i / NS * TAU
            seg_start = a + 0.05
            seg_end = a + TAU / NS - 0.05
            lit = 1.0 if (level * 1.25 > ((i * 3) % NS) / NS) else 0.0
            gl = 0.22 + 0.55 * lit + 0.15 * (math.sin(self._elapsed * 2 + i) ** 2)
            pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), int((0.1 + 0.16 * lit) * 255)), br * 0.17)
            painter.setPen(pen); painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawArc(QRectF(cx - br, cy - br, br * 2, br * 2),
                           int(seg_start * 180 / math.pi * 16), int((seg_end - seg_start) * 180 / math.pi * 16))
            pen_glow = QPen(QColor(255, 255, 255, int(gl * 120)), 6)
            painter.setPen(pen_glow)
            painter.drawArc(QRectF(cx - br * 1.085, cy - br * 1.085, br * 2.17, br * 2.17),
                           int(seg_start * 180 / math.pi * 16), int((seg_end - seg_start) * 180 / math.pi * 16))

        # Outer circle
        pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), 56), 1)
        painter.setPen(pen)
        painter.drawEllipse(QPointF(cx, cy), br * 1.2, br * 1.2)

        # Tick marks (72)
        for i in range(72):
            a = -self._a1 * 0.5 + i / 72 * TAU
            tick_len = 0.03 if (i % 6) else 0.07
            alpha = 0.25 if (i % 6) else 0.6
            pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), int(alpha * 255)), 1)
            painter.setPen(pen)
            painter.drawLine(
                QPointF(cx + math.cos(a) * br * 1.2, cy + math.sin(a) * br * 1.2),
                QPointF(cx + math.cos(a) * br * (1.2 + tick_len), cy + math.sin(a) * br * (1.2 + tick_len)),
            )

        # Middle ring: 3 counter-rotating arcs
        for i in range(3):
            a = self._a2 + i * TAU / 3
            pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), int((0.3 + level * 0.3) * 255)), br * 0.05)
            painter.setPen(pen)
            painter.drawArc(QRectF(cx - br * 0.72, cy - br * 0.72, br * 1.44, br * 1.44),
                           int(a * 180 / math.pi * 16), int(1.5 * 180 / math.pi * 16))

        # Inner ring: 24 segments
        for i in range(24):
            a = self._a3 + i / 24 * TAU
            if i % 4 == 3:
                continue
            alpha = 0.25 + level * 0.5 * (math.sin(self._elapsed * 10 + i) ** 2) + think * 0.2
            pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), int(alpha * 255)), br * 0.07)
            painter.setPen(pen)
            painter.drawArc(QRectF(cx - br * 0.47, cy - br * 0.47, br * 0.94, br * 0.94),
                           int(a * 180 / math.pi * 16), int((TAU / 24 - 0.05) * 180 / math.pi * 16))

        # Spokes
        for i in range(6):
            a = self._a1 * 2 + i * TAU / 6
            pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), int((0.3 + level * 0.4) * 255)), 1.5)
            painter.setPen(pen)
            painter.drawLine(
                QPointF(cx + math.cos(a) * br * 0.26, cy + math.sin(a) * br * 0.26),
                QPointF(cx + math.cos(a) * br * 0.42, cy + math.sin(a) * br * 0.42),
            )

        # Theme-specific energy effect overlay
        if energy == "lightning":
            # Electric blue arcs and sparks between rings (Arc Reactor / Solar Flare)
            for i in range(8):
                a = self._a1 * 1.5 + i * TAU / 8
                a_end = a + 0.35 + 0.2 * math.sin(self._elapsed * 4 + i)
                pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), 200), 2.5)
                painter.setPen(pen)
                x1 = cx + math.cos(a) * br * 0.45
                y1 = cy + math.sin(a) * br * 0.45
                x2 = cx + math.cos(a_end) * br * 1.18
                y2 = cy + math.sin(a_end) * br * 1.18
                # Jagged lightning path
                for j in range(4):
                    t0 = j / 4.0
                    t1 = (j + 1) / 4.0
                    jx = x1 + (x2 - x1) * t1 + (random.random() - 0.5) * 12
                    jy = y1 + (y2 - y1) * t1 + (random.random() - 0.5) * 12
                    if j == 0:
                        painter.drawLine(QPointF(x1, y1), QPointF(jx, jy))
                    else:
                        painter.drawLine(QPointF(px, py), QPointF(jx, jy))
                    px, py = jx, jy
                # Bright node at end
                painter.setBrush(QColor(255, 255, 255, 180))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(QPointF(x2, y2), 3, 3)
            # Blue electric sparks
            for i in range(12):
                a = self._a1 * 0.7 + i * TAU / 12
                r = br * (0.5 + 0.5 * ((self._elapsed * 1.5 + i * 0.15) % 1.0))
                sx = cx + math.cos(a) * r
                sy = cy + math.sin(a) * r
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(150, 220, 255, 180))
                painter.drawEllipse(QPointF(sx, sy), 2, 2)
        elif energy == "plasma":
            # Organic violet plasma clouds + flowing energy veins + filaments
            for i in range(6):
                a = self._a1 * 0.5 + i * TAU / 6
                r = br * (0.5 + 0.35 * math.sin(self._elapsed + i))
                x = cx + math.cos(a) * r * 0.4
                y = cy + math.sin(a) * r * 0.4
                pl_glow = QRadialGradient(x, y, br * 0.85)
                pg = QColor(primary); pg.setAlpha(110)
                pl_glow.setColorAt(0, pg)
                pg2 = QColor(primary); pg2.setAlpha(0)
                pl_glow.setColorAt(1, pg2)
                painter.setBrush(pl_glow); painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(QPointF(x, y), br * 0.85, br * 0.85)
            # Energy veins
            for i in range(10):
                a = self._a2 + i * TAU / 10
                pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), 130), 1.2)
                painter.setPen(pen)
                painter.drawLine(QPointF(cx, cy), QPointF(cx + math.cos(a) * br * 1.25, cy + math.sin(a) * br * 1.25))
            # Filaments
            for i in range(6):
                a = self._a1 * 1.3 + i * TAU / 6
                pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), 160), 2)
                painter.setPen(pen)
                painter.drawArc(QRectF(cx - br * 0.65, cy - br * 0.65, br * 1.3, br * 1.3),
                               int(a * 180 / math.pi * 16), int(110 * 16))
        elif energy == "flow":
            # Flowing green water waves + spiral currents
            for i in range(4):
                a = self._a1 * 0.7 + i * TAU / 4
                pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), 170), 2)
                painter.setPen(pen)
                for j in range(4):
                    r0 = br * (0.5 + j * 0.15)
                    wave_a = a + j * 0.3 + 0.2 * math.sin(self._elapsed * 1.5 + j)
                    painter.drawArc(QRectF(cx - r0, cy - r0, r0 * 2, r0 * 2),
                                   int(wave_a * 180 / math.pi * 16), int(70 * 16))
            # Spiral current
            for i in range(16):
                t = i / 16.0
                a = self._a2 + t * TAU * 1.5
                r = br * (0.2 + 0.9 * t)
                x = cx + math.cos(a) * r
                y = cy + math.sin(a) * r
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(primary.red(), primary.green(), primary.blue(), int(150 * (1 - t))))
                painter.drawEllipse(QPointF(x, y), 2.5, 2.5)
            # Green particles
            for i in range(10):
                a = self._a1 + i * TAU / 10
                r = br * (0.3 + 0.7 * ((self._elapsed * 0.8 + i * 0.1) % 1.0))
                gx = cx + math.cos(a) * r
                gy = cy + math.sin(a) * r
                painter.setBrush(QColor(120, 255, 180, 160))
                painter.drawEllipse(QPointF(gx, gy), 2, 2)
        elif energy == "sparks":
            # Aggressive dark red sparks + energy pulses
            for i in range(14):
                a = self._a1 * 1.8 + i * TAU / 14
                r = br * (0.55 + 0.45 * ((self._elapsed * 2.5 + i * 0.07) % 1.0))
                sx = cx + math.cos(a) * r
                sy = cy + math.sin(a) * r
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(255, 60, 60, 220))
                painter.drawEllipse(QPointF(sx, sy), 2.5, 2.5)
            # Dark red energy arcs
            for i in range(6):
                a = self._a1 + i * TAU / 6
                pen = QPen(QColor(180, 20, 20, 180), 2.5)
                painter.setPen(pen)
                painter.drawArc(QRectF(cx - br * 0.8, cy - br * 0.8, br * 1.6, br * 1.6),
                               int(a * 180 / math.pi * 16), int(30 * 16))
        elif energy == "crystal":
            # Frost crystals + cold light reflections
            for i in range(10):
                a = self._a1 * 0.4 + i * TAU / 10
                pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), 180), 1.5)
                painter.setPen(pen)
                painter.drawLine(QPointF(cx, cy), QPointF(cx + math.cos(a) * br * 1.15, cy + math.sin(a) * br * 1.15))
            # Ice crystal fragments
            for i in range(12):
                a = self._a1 * 0.7 + i * TAU / 12
                r = br * (0.5 + 0.4 * math.sin(self._elapsed * 1.2 + i))
                cx2 = cx + math.cos(a) * r
                cy2 = cy + math.sin(a) * r
                # Tiny ice crystal (diamond)
                painter.setPen(QPen(QColor(200, 240, 255, 200), 1))
                size = 3 + 1.5 * math.sin(self._elapsed * 2 + i)
                painter.drawLine(QPointF(cx2 - size, cy2), QPointF(cx2 + size, cy2))
                painter.drawLine(QPointF(cx2, cy2 - size), QPointF(cx2, cy2 + size))
        elif energy == "sun":
            # Golden sun rays + warm plasma flames
            for i in range(20):
                a = self._a1 * 0.2 + i * TAU / 20
                pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), 200), 2.5)
                painter.setPen(pen)
                painter.drawLine(QPointF(cx + math.cos(a) * br * 0.3, cy + math.sin(a) * br * 0.3),
                               QPointF(cx + math.cos(a) * br * 1.45, cy + math.sin(a) * br * 1.45))
            # Plasma flames (animated)
            for i in range(8):
                a = self._a1 * 0.35 + i * TAU / 8
                r = br * 1.0 + br * 0.15 * math.sin(self._elapsed * 2.5 + i)
                x1 = cx + math.cos(a) * br * 0.8
                y1 = cy + math.sin(a) * br * 0.8
                x2 = cx + math.cos(a + 0.12 * math.sin(self._elapsed * 3 + i)) * r
                y2 = cy + math.sin(a + 0.12 * math.sin(self._elapsed * 3 + i)) * r
                pen = QPen(QColor(255, 220, 120, 180), 3)
                painter.setPen(pen)
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
            # Golden sparks
            for i in range(10):
                a = self._a1 * 0.6 + i * TAU / 10
                r = br * (0.5 + 0.5 * ((self._elapsed * 1.8 + i * 0.08) % 1.0))
                sx = cx + math.cos(a) * r
                sy = cy + math.sin(a) * r
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(255, 230, 150, 200))
                painter.drawEllipse(QPointF(sx, sy), 2, 2)
        elif energy == "pulse":
            # Magenta data pulses + network particles
            for i in range(10):
                a = self._a1 + i * TAU / 10
                r = br * 0.8
                nx = cx + math.cos(a) * r
                ny = cy + math.sin(a) * r
                pulse_pos = (self._elapsed * 0.7 + i * 0.08) % 1.0
                pr = br * 0.08 * (0.5 + 0.5 * pulse_pos)
                g = QRadialGradient(nx, ny, pr * 2.5)
                gc = QColor(primary); gc.setAlpha(int(220 * pulse_pos))
                g.setColorAt(0, gc)
                gc2 = QColor(primary); gc2.setAlpha(0)
                g.setColorAt(1, gc2)
                painter.setBrush(g); painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(QPointF(nx, ny), pr * 2.5, pr * 2.5)
            # Moving data dots between network nodes
            for i in range(10):
                j = (i + 3) % 10
                a1 = self._a1 + i * TAU / 10
                a2 = self._a1 + j * TAU / 10
                t = (self._elapsed * 1.0 + i * 0.15) % 1.0
                nx = (math.cos(a1) * 0.8 * (1 - t) + math.cos(a2) * 0.8 * t) * br
                ny = (math.sin(a1) * 0.8 * (1 - t) + math.sin(a2) * 0.8 * t) * br
                painter.setBrush(QColor(255, 150, 220, 200))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(QPointF(cx + nx, cy + ny), 2, 2)
        elif energy == "inward":
            # Inward-pulling particles + distorted ring energy
            for layer in range(3):
                for i in range(10):
                    a = self._a2 + i * TAU / 10 + layer * 0.5
                    t = (self._elapsed * 0.5 + i * 0.08 + layer * 0.3) % 1.0
                    r = br * (0.15 + 0.85 * (1.0 - t))
                    x = cx + math.cos(a) * r
                    y = cy + math.sin(a) * r
                    c = QColor(primary); c.setAlpha(int(220 * (1.0 - t)))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(c)
                    painter.drawEllipse(QPointF(x, y), 1 + layer, 1 + layer)

        # Core (identical structure to BASIC)
        core_r = br * (0.24 + level * 0.12 + 0.05 * (1 if speak > 0.5 else 0))
        core_glow = QRadialGradient(cx, cy, core_r * 3.0)
        gc = QColor(self._core_color); gc.setAlpha(int((0.75 + level * 0.25) * 255))
        core_glow.setColorAt(0, gc)
        gc2 = QColor(self._core_color); gc2.setAlpha(0)
        core_glow.setColorAt(1, gc2)
        painter.setBrush(core_glow); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), core_r * 3.0, core_r * 3.0)

        core_glow2 = QRadialGradient(cx, cy, core_r * 2)
        gc = QColor(235, 252, 255, 255)
        core_glow2.setColorAt(0, gc)
        gc2 = QColor(235, 252, 255, 0)
        core_glow2.setColorAt(1, gc2)
        painter.setBrush(core_glow2)
        painter.drawEllipse(QPointF(cx, cy), core_r * 2, core_r * 2)

        for scale, alpha in ((3.0, 60), (2.0, 110), (1.4, 170)):
            lg = QRadialGradient(cx, cy, core_r * scale)
            lc = QColor(255, 255, 255, alpha)
            lg.setColorAt(0, lc)
            lc2 = QColor(255, 255, 255, 0)
            lg.setColorAt(1, lc2)
            painter.setBrush(lg); painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(cx, cy), core_r * scale, core_r * scale)

        pen = QPen(QColor(255, 255, 255, int(0.9 * 255)), 2)
        painter.setPen(pen); painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), core_r, core_r)

    def draw_arc(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        self._draw_variant(painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params)

    def draw_plasma(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        self._draw_variant(painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params)

    def draw_lightning(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        self._draw_variant(painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params)

    def draw_crystal(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        self._draw_variant(painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params)

    def draw_crimson(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        self._draw_variant(painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params)

    def draw_frost(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        self._draw_variant(painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params)

    def draw_sun(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        self._draw_variant(painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params)

    def draw_void(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        self._draw_variant(painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params)

    def draw_neural(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        self._draw_variant(painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params)

    def draw_aura(self, painter, cx, cy, R, color_hex, layers=7):
        """Draw a large cinematic multi-layer additive aura around the core.

        Phase 63.1: the aura is a pure function of the widget geometry and
        the theme colour (no animation). Cache it as a QPixmap keyed on
        (w, h, cx, cy, R, color, layers) so the four gradient ellipses are
        rasterised once instead of every frame. The cached image is drawn
        with CompositionMode_Plus to reproduce the original additive blend.
        """
        widget_w = self.width()
        widget_h = self.height()
        key = (widget_w, widget_h, round(cx, 1), round(cy, 1), round(R, 1),
               color_hex, layers, _AURAS_VERSION)
        cache = getattr(self, "_aura_cache", None)
        pixmap = None
        if cache is not None and cache[0] == key:
            pixmap = cache[1]
        if pixmap is None:
            pixmap = QPixmap(widget_w, widget_h)
            pixmap.fill(QColor(0, 0, 0, 0))
            pp = QPainter(pixmap)
            pp.setRenderHint(QPainter.RenderHint.Antialiasing)
            for i in range(layers):
                r = R * min(1.5, 1.0 + i * 0.15)
                glow = QRadialGradient(cx, cy, r)
                c = QColor(color_hex)
                c.setAlpha(int((0.18 - i * 0.025) * 255))
                glow.setColorAt(0, c)
                c2 = QColor(color_hex)
                c2.setAlpha(0)
                glow.setColorAt(0.5, c2)
                glow.setColorAt(1, c2)
                pp.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
                pp.setBrush(glow)
                pp.setPen(Qt.PenStyle.NoPen)
                pp.drawEllipse(QPointF(cx, cy), r, r)
            # Inner bright core glow
            inner_glow = QRadialGradient(cx, cy, R * 1.5)
            c = QColor(color_hex)
            c.setAlpha(200)
            inner_glow.setColorAt(0, c)
            c2 = QColor(color_hex)
            c2.setAlpha(0)
            inner_glow.setColorAt(0.4, c2)
            inner_glow.setColorAt(1, c2)
            pp.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
            pp.setBrush(inner_glow)
            pp.drawEllipse(QPointF(cx, cy), R * 1.5, R * 1.5)
            pp.end()
            self._aura_cache = (key, pixmap)

        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        painter.drawPixmap(0, 0, pixmap)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

    def draw_depth_rings(self, painter, cx, cy, R, color_hex, count=5, rotation=0.0):
        """Draw concentric depth rings with metallic shading.

        Phase 63.1: the static ring ellipses (shadow + main) are cached as a
        QPixmap keyed on geometry/colour; only the rotating highlight arcs
        are drawn live.
        """
        key = (self.width(), self.height(), round(cx, 1), round(cy, 1),
               round(R, 1), color_hex, count)
        cache = getattr(self, "_depth_rings_cache", None)
        pixmap = None
        if cache is not None and cache[0] == key:
            pixmap = cache[1]
        if pixmap is None:
            pixmap = QPixmap(self.width(), self.height())
            pixmap.fill(QColor(0, 0, 0, 0))
            pp = QPainter(pixmap)
            pp.setRenderHint(QPainter.RenderHint.Antialiasing)
            for i in range(count):
                r = R * (0.3 + i * 0.15)
                pp.setPen(QPen(QColor(0, 0, 0, 80), 3))
                pp.drawEllipse(QPointF(cx + 2, cy + 2), r, r)
                pp.setPen(QPen(QColor(color_hex), 1.5))
                pp.drawEllipse(QPointF(cx, cy), r, r)
            pp.end()
            self._depth_rings_cache = (key, pixmap)

        painter.drawPixmap(0, 0, pixmap)
        for i in range(count):
            r = R * (0.3 + i * 0.15)
            pen = QPen(QColor(255, 255, 255, 60), 0.5)
            painter.setPen(pen)
            painter.drawArc(QRectF(cx - r, cy - r, r * 2, r * 2),
                           int((rotation + i * 0.5) * 180 / math.pi * 16),
                           int(60 * 16))

    def draw_particles(self, painter, cx, cy, R, color_hex, count=20, speed=1.0, inward=False):
        """Draw animated energy particles."""
        for i in range(count):
            if inward:
                t = (self._elapsed * speed * 0.3 + i * 0.05) % 1.0
                r = R * (1.5 - t * 1.2)
            else:
                t = (self._elapsed * speed * 0.2 + i * 0.05) % 1.0
                r = R * (0.3 + t * 1.2)
            a = self._a1 * 0.5 + i * TAU / count
            x = cx + math.cos(a) * r
            y = cy + math.sin(a) * r
            size = 1 + (i % 3)
            alpha = int(200 * (1.0 - abs(t - 0.5) * 2))
            c = QColor(color_hex)
            c.setAlpha(max(20, alpha))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(c)
            painter.drawEllipse(QPointF(x, y), size, size)

    def apply_theme(self, theme, accent):
        if accent:
            self._core_color = accent
            self._accent = accent

    def apply_core_theme(self, core_theme):
        try:
            from jarvis.core_themes import core_hex, resolve_core_theme
            key = resolve_core_theme(core_theme)
            self._core_theme_name = key
            self._core_color = core_hex(key)
            self._accent = self._core_color
            # Determine render style from theme key
            self._render_style = _STYLE_MAP.get(key, "reactor")
            self.update()
        except Exception:
            pass

    @property
    def core_theme_name(self) -> str:
        return self._core_theme_name

    def set_hud_state(self, state) -> None:
        """Force the HUD core to a voice state without touching global state."""
        if isinstance(state, JarvisState):
            target = state
        else:
            mapping = {
                "LISTENING": JarvisState.LISTENING,
                "PROCESSING": JarvisState.THINKING,
                "THINKING": JarvisState.THINKING,
                "SPEAKING": JarvisState.SPEAKING,
            }
            target = mapping.get(str(state).upper())
        if target is None:
            return
        self._hud_state_override = target
        self._state = target
        self.update()

    def clear_hud_state(self) -> None:
        """Return the core to the global activity state (used on hide)."""
        self._hud_state_override = None
        self.update()

    def set_error(self, active: bool) -> None:
        """No-op visual error handling; the overlay hides on error instead."""
        self.update()

    def set_visibility_opacity(self, opacity: float, duration_ms: int = 180) -> None:
        """Fade the reactor surface smoothly (0..1).

        The original render path is unchanged. Opacity is applied to the
        widget surface; when opacity reaches 0 the caller should hide the
        widget. The Energy Core screen does not call this (opacity 1.0).
        """
        opacity = max(0.0, min(1.0, float(opacity)))
        if opacity == self._fade:
            return
        if abs(opacity - self._fade) < 0.01 and self._fade_timer.isActive():
            # Already animating; let the timer finish.
            return
        # Smooth easing towards the target rather than a hard jump.
        self._fade_target = opacity
        # Move at least 0.01 per tick so the timer always terminates even
        # when the requested step is very small (duration_ms very large).
        self._fade_speed = max(0.01, 1000.0 / max(1, duration_ms) * 0.01)
        self._fade_timer.start()
        self._tick_fade()

    def _tick_fade(self) -> None:
        step = self._fade_speed
        if self._fade < self._fade_target:
            target = min(self._fade_target, self._fade + step)
        elif self._fade > self._fade_target:
            target = max(self._fade_target, self._fade - step)
        else:
            target = self._fade
        # Clamp the last step so the timer always reaches the target exactly
        # (floating-point accumulation otherwise leaves it one step short).
        if abs(target - self._fade_target) <= step * 0.5:
            target = self._fade_target
        if target == self._fade:
            self._fade_timer.stop()
            self.update()
            return
        self._fade = target
        if self._fade == self._fade_target:
            self._fade_timer.stop()
        self.update()

    def set_outer_glow(self, enabled: bool) -> None:
        """Enable a subtle outer glow matching the active theme colour."""
        self._enable_outer_glow = bool(enabled)
        self.update()

    def set_edge_light(self, enabled: bool) -> None:
        """Enable a very subtle edge light/reflection."""
        self._edge_light = bool(enabled)
        self.update()
