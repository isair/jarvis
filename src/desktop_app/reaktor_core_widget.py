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
from PyQt6.QtGui import QColor, QPen, QPainter, QRadialGradient
from PyQt6.QtWidgets import QWidget

from jarvis.activity import JarvisState, get_jarvis_state
from jarvis.core_themes import resolve_core_theme as _resolve_core_theme
from jarvis.mic_level import read_mic_level

TAU = math.pi * 2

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
        self._elapsed = 0.0
        self._last = time.monotonic()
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

    def _tick(self):
        now = time.monotonic()
        dt = max(0.0, min(0.05, now - self._last))
        self._last = now
        self._elapsed += dt
        try:
            st = get_jarvis_state().state
        except Exception:
            st = self._state
        self._state = st
        is_thinking = (st == JarvisState.THINKING)
        is_speaking = (st == JarvisState.SPEAKING)
        is_listening = (st == JarvisState.LISTENING)
        if is_speaking:
            # Actual TTS audio level drives the reactor during speech.
            level = get_ui_audio_level()
        else:
            level = 0.0
            try:
                ml = read_mic_level(max_age_s=0.75)
                if ml is not None:
                    level = float(ml)
            except Exception:
                level = 0.0
        speed_think = 1.6 if is_thinking else (0.3 if is_speaking else 0.0)
        speed_speak = 0.5 if is_speaking else 0.0
        self._a1 += dt * (0.18 + speed_think + speed_speak * 0.3)
        self._a2 -= dt * (0.3 + speed_think * 1.3 + speed_speak * 0.5)
        self._a3 += dt * (0.9 + speed_think * 2.5 + level * 2)
        now = time.monotonic()
        if now - getattr(self, "_last_paint", 0.0) >= 1.0 / 30.0:
            self._last_paint = now
            self.update()

    def _style_params(self):
        """Return visual parameters for the current render style."""
        style = getattr(self, "_render_style", "reactor")
        params = {
            "reactor": {"bg": "#06222d", "rings": 5, "particles": 24, "speed": 1.0, "shape": "circle", "inward": False, "layers": 4},
            "arc": {"bg": "#031018", "rings": 3, "particles": 12, "speed": 1.2, "shape": "triangle", "inward": False, "layers": 3},
            "plasma": {"bg": "#0a0510", "rings": 2, "particles": 30, "speed": 0.8, "shape": "circle", "inward": False, "layers": 5},
            "crystal": {"bg": "#05100a", "rings": 6, "particles": 18, "speed": 1.1, "shape": "hexagon", "inward": False, "layers": 3},
            "crimson": {"bg": "#1a0505", "rings": 4, "particles": 20, "speed": 1.3, "shape": "circle", "inward": False, "layers": 4},
            "frost": {"bg": "#05101a", "rings": 7, "particles": 24, "speed": 0.9, "shape": "star", "inward": False, "layers": 3},
            "sun": {"bg": "#1a1005", "rings": 8, "particles": 32, "speed": 1.4, "shape": "circle", "inward": False, "layers": 5},
            "neural": {"bg": "#050510", "rings": 3, "particles": 12, "speed": 1.0, "shape": "circle", "inward": False, "layers": 3},
            "void": {"bg": "#020205", "rings": 2, "particles": 28, "speed": 0.7, "shape": "circle", "inward": True, "layers": 4},
            "lightning": {"bg": "#05051a", "rings": 4, "particles": 20, "speed": 1.5, "shape": "circle", "inward": False, "layers": 3},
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
        st = self._state
        is_thinking = (st == JarvisState.THINKING)
        is_speaking = (st == JarvisState.SPEAKING)
        is_listening = (st == JarvisState.LISTENING)
        level = 0.0
        try:
            ml = read_mic_level(max_age_s=0.75)
            if ml is not None:
                level = float(ml)
        except Exception:
            level = 0.0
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
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2
        R = min(w, h) * 0.30
        st = self._state
        is_thinking = (st == JarvisState.THINKING)
        is_speaking = (st == JarvisState.SPEAKING)
        is_listening = (st == JarvisState.LISTENING)
        is_error = (st == JarvisState.IDLE and False)
        # audio level
        level = 0.0
        try:
            ml = read_mic_level(max_age_s=0.75)
            if ml is not None:
                level = float(ml)
        except Exception:
            level = 0.0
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
        painter.fillRect(0, 0, w, h, bg)
        self.draw_aura(painter, cx, cy, R, self._core_color, params.get("layers", 3))
        self.draw_depth_rings(painter, cx, cy, R, self._core_color, params.get("rings", 4), self._a1)
        self.draw_particles(painter, cx, cy, R, self._core_color, params.get("particles", 16), params.get("speed", 1.0), params.get("inward", False))

        br = R * pulse
        primary = self._core_qcolor(255)
        # lighter composite via global alpha manual
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        # core glow
        glow = QRadialGradient(cx, cy, br * 3.6)
        gc = QColor(self._core_color); gc.setAlpha(int((0.32 + level * 0.3) * 255))
        glow.setColorAt(0, gc)
        gc2 = QColor(self._core_color); gc2.setAlpha(0)
        glow.setColorAt(1, gc2)
        painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), br * 3.6, br * 3.6)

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
        bloom = QRadialGradient(cx, cy, br * 1.5)
        bc = QColor(self._core_color); bc.setAlpha(int((0.18 + level * 0.25) * 255))
        bloom.setColorAt(0, bc)
        bc2 = QColor(self._core_color); bc2.setAlpha(0)
        bloom.setColorAt(1, bc2)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        painter.setBrush(bloom); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), br * 1.5, br * 1.5)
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
        core_r = br * (0.24 + level * 0.12 + 0.05 * (1 if is_speaking else 0))
        core_glow = QRadialGradient(cx, cy, core_r * 4.6)
        gc = QColor(self._core_color); gc.setAlpha(int((0.75 + level * 0.25) * 255))
        core_glow.setColorAt(0, gc)
        gc2 = QColor(self._core_color); gc2.setAlpha(0)
        core_glow.setColorAt(1, gc2)
        painter.setBrush(core_glow); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), core_r * 4.6, core_r * 4.6)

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
            painter.drawEllipse(QPointF(cx, cy), br * (1.36 + level * 0.2), br * (1.36 + level * 0.2))

        painter.setOpacity(1.0)



    def draw_arc(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        """Arc Reactor: multi-layer triangular reactor core with cyan energy."""
        bg = QRadialGradient(cx, cy, max(w, h) * 0.75)
        bg.setColorAt(0, QColor(params["bg"]))
        bg.setColorAt(1, QColor("#010406"))
        painter.fillRect(0, 0, w, h, bg)
        self.draw_aura(painter, cx, cy, R, self._core_color, params.get("layers", 4))
        self.draw_depth_rings(painter, cx, cy, R, self._core_color, params.get("rings", 6), self._a1)
        self.draw_particles(painter, cx, cy, R, self._core_color, params.get("particles", 24), params.get("speed", 1.2), params.get("inward", False))
        primary = QColor(self._core_color)
        secondary = QColor(primary)
        secondary.setAlpha(180)
        tertiary = QColor(255, 255, 255)
        tertiary.setAlpha(120)

        # Three rotating triangular shells
        for shell in range(3):
            shell_r = R * (0.7 + shell * 0.18)
            for i in range(3):
                a = self._a1 * (1.0 + shell * 0.3) + i * TAU / 3
                pen = QPen(primary, 2 + shell)
                painter.setPen(pen)
                pts = []
                for j in range(3):
                    ang = a + j * TAU / 3
                    pts.append(QPointF(cx + math.cos(ang) * shell_r, cy + math.sin(ang) * shell_r))
                painter.drawPolygon(pts[0], pts[1], pts[2])

        # Concentric energy rings
        for r in [0.45, 0.75, 1.05, 1.35]:
            pen = QPen(secondary, 1.2)
            pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawEllipse(QPointF(cx, cy), R * r, R * r)

        # Energy channels connecting vertices
        for i in range(3):
            a = self._a1 * 0.8 + i * TAU / 3
            pen = QPen(primary, 2)
            painter.setPen(pen)
            painter.drawLine(QPointF(cx, cy), QPointF(cx + math.cos(a) * R * 1.15, cy + math.sin(a) * R * 1.15))

        # Secondary rotated triangle shell
        for i in range(3):
            a = self._a1 * 1.6 + i * TAU / 3
            pen = QPen(secondary, 1.5)
            painter.setPen(pen)
            pts = []
            for j in range(3):
                ang = a + j * TAU / 3
                pts.append(QPointF(cx + math.cos(ang) * R * 0.92, cy + math.sin(ang) * R * 0.92))
            painter.drawPolygon(pts[0], pts[1], pts[2])

        # Inner bright core - white-hot center
        glow = QRadialGradient(cx, cy, R * 0.7)
        gc = QColor(255, 255, 255); gc.setAlpha(200)
        glow.setColorAt(0, gc)
        gc_mid = QColor(primary); gc_mid.setAlpha(180)
        glow.setColorAt(0.35, gc_mid)
        gc2 = QColor(primary); gc2.setAlpha(0)
        glow.setColorAt(1, gc2)
        painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), R * 0.7, R * 0.7)

        # Outer luminous ring
        pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), 60), 2)
        painter.setPen(pen)
        painter.drawEllipse(QPointF(cx, cy), R * 1.4, R * 1.4)

        # Energy arcs between shells
        for i in range(6):
            a = self._a1 * 0.5 + i * TAU / 6
            pen = QPen(QColor(200, 230, 255), 1)
            painter.setPen(pen)
            painter.drawArc(QRectF(cx - R * 0.85, cy - R * 0.85, R * 1.7, R * 1.7),
                           int(a * 180 / math.pi * 16), int(45 * 16))

    def draw_plasma(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        """Plasma Core: organic clouds and energy veins."""
        bg = QRadialGradient(cx, cy, max(w, h) * 0.75)
        bg.setColorAt(0, QColor(params["bg"]))
        bg.setColorAt(1, QColor("#010406"))
        painter.fillRect(0, 0, w, h, bg)
        self.draw_aura(painter, cx, cy, R, self._core_color, params.get("layers", 3))
        self.draw_depth_rings(painter, cx, cy, R, self._core_color, params.get("rings", 4), self._a1)
        self.draw_particles(painter, cx, cy, R, self._core_color, params.get("particles", 16), params.get("speed", 1.0), params.get("inward", False))
        primary = QColor(self._core_color)
        # Organic plasma clouds
        for i in range(5):
            a = self._a1 * 0.5 + i * TAU / 5
            r = R * (0.5 + 0.3 * math.sin(self._elapsed + i))
            x = cx + math.cos(a) * r * 0.3
            y = cy + math.sin(a) * r * 0.3
            glow = QRadialGradient(x, y, R * 0.8)
            gc = QColor(self._core_color); gc.setAlpha(80)
            glow.setColorAt(0, gc)
            gc2 = QColor(self._core_color); gc2.setAlpha(0)
            glow.setColorAt(1, gc2)
            painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(x, y), R * 0.8, R * 0.8)
        # Energy veins (lines from center)
        for i in range(8):
            a = self._a2 + i * TAU / 8
            pen = QPen(primary, 1)
            painter.setPen(pen)
            painter.drawLine(QPointF(cx, cy), QPointF(cx + math.cos(a) * R * 1.5, cy + math.sin(a) * R * 1.5))
        # Plasma filaments
        for i in range(6):
            a = self._a1 + i * TAU / 6
            r = R * 0.6
            pen = QPen(primary, 2)
            painter.setPen(pen)
            painter.drawArc(QRectF(cx - r, cy - r, r * 2, r * 2),
                           int(a * 180 / math.pi * 16), int(120 * 16))
        # Core glow
        glow = QRadialGradient(cx, cy, R * 0.9)
        gc = QColor(self._core_color); gc.setAlpha(200)
        glow.setColorAt(0, gc)
        gc2 = QColor(self._core_color); gc2.setAlpha(0)
        glow.setColorAt(0.6, gc2)
        glow.setColorAt(1, gc2)
        painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), R * 0.9, R * 0.9)

    def draw_lightning(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        """Lightning Core: electric arcs and bolts."""
        bg = QRadialGradient(cx, cy, max(w, h) * 0.75)
        bg.setColorAt(0, QColor(params["bg"]))
        bg.setColorAt(1, QColor("#010406"))
        painter.fillRect(0, 0, w, h, bg)
        self.draw_aura(painter, cx, cy, R, self._core_color, params.get("layers", 3))
        self.draw_depth_rings(painter, cx, cy, R, self._core_color, params.get("rings", 4), self._a1)
        self.draw_particles(painter, cx, cy, R, self._core_color, params.get("particles", 16), params.get("speed", 1.0), params.get("inward", False))
        primary = QColor(self._core_color)
        # Main electric arcs (6 primary bolts)
        for i in range(6):
            a1 = self._a1 + i * TAU / 6
            a2 = a1 + 0.5 + 0.3 * math.sin(self._elapsed * 3 + i)
            pts = [QPointF(cx, cy)]
            for j in range(5):
                t = j / 4.0
                x = cx + (math.cos(a1) * (1-t) + math.cos(a2) * t) * R * (0.5 + t * 0.8)
                y = cy + (math.sin(a1) * (1-t) + math.sin(a2) * t) * R * (0.5 + t * 0.8)
                pts.append(QPointF(x + (random.random()-0.5)*10, y + (random.random()-0.5)*10))
            pen = QPen(primary, 2)
            painter.setPen(pen)
            for j in range(len(pts)-1):
                painter.drawLine(pts[j], pts[j+1])
        # Secondary branches
        for i in range(6):
            a = self._a1 + i * TAU / 6 + 0.3
            pen = QPen(primary, 1)
            painter.setPen(pen)
            for j in range(3):
                r1 = R * (0.5 + j * 0.3)
                r2 = R * (0.5 + (j+1) * 0.3)
                x1 = cx + math.cos(a) * r1
                y1 = cy + math.sin(a) * r1
                x2 = cx + math.cos(a + 0.2) * r2
                y2 = cy + math.sin(a + 0.2) * r2
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
        # Electric nodes
        for i in range(6):
            a = self._a1 + i * TAU / 6
            r = R * 1.2
            x = cx + math.cos(a) * r
            y = cy + math.sin(a) * r
            glow = QRadialGradient(x, y, 8)
            gc = QColor(self._core_color); gc.setAlpha(200)
            glow.setColorAt(0, gc)
            gc2 = QColor(self._core_color); gc2.setAlpha(0)
            glow.setColorAt(1, gc2)
            painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(x, y), 8, 8)
        # Core glow
        glow = QRadialGradient(cx, cy, R * 1.5)
        gc = QColor(self._core_color); gc.setAlpha(180)
        glow.setColorAt(0, gc)
        gc2 = QColor(self._core_color); gc2.setAlpha(0)
        glow.setColorAt(1, gc2)
        painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), R * 1.5, R * 1.5)

    def draw_crystal(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        """Crystal Core: hexagonal facets and geometric edges."""
        bg = QRadialGradient(cx, cy, max(w, h) * 0.75)
        bg.setColorAt(0, QColor(params["bg"]))
        bg.setColorAt(1, QColor("#010406"))
        painter.fillRect(0, 0, w, h, bg)
        self.draw_aura(painter, cx, cy, R, self._core_color, params.get("layers", 3))
        self.draw_depth_rings(painter, cx, cy, R, self._core_color, params.get("rings", 4), self._a1)
        self.draw_particles(painter, cx, cy, R, self._core_color, params.get("particles", 16), params.get("speed", 1.0), params.get("inward", False))
        primary = QColor(self._core_color)
        # Multiple hexagonal crystal layers
        for ring in range(1, 5):
            r = R * ring * 0.3
            pen = QPen(primary, 1.5)
            painter.setPen(pen)
            pts = []
            for i in range(6):
                a = self._a1 + i * TAU / 6 + ring * 0.1
                pts.append(QPointF(cx + math.cos(a) * r, cy + math.sin(a) * r))
            for i in range(6):
                painter.drawLine(pts[i], pts[(i+1)%6])
        # Crystal facets (triangles from center)
        for i in range(6):
            a = self._a1 + i * TAU / 6
            pen = QPen(primary, 1)
            painter.setPen(pen)
            mid = R * 0.6
            pts = [QPointF(cx, cy),
                   QPointF(cx + math.cos(a) * R * 1.2, cy + math.sin(a) * R * 1.2),
                   QPointF(cx + math.cos(a + TAU/6) * R * 1.2, cy + math.sin(a + TAU/6) * R * 1.2)]
            painter.drawPolygon(pts[0], pts[1], pts[2])
        # Light refraction highlights
        for i in range(6):
            a = self._a1 + i * TAU / 6 + 0.3
            pen = QPen(QColor(255, 255, 255, 80), 1)
            painter.setPen(pen)
            painter.drawLine(QPointF(cx, cy), QPointF(cx + math.cos(a) * R * 1.0, cy + math.sin(a) * R * 1.0))
        # Core glow
        glow = QRadialGradient(cx, cy, R)
        gc = QColor(self._core_color); gc.setAlpha(220)
        glow.setColorAt(0, gc)
        gc2 = QColor(self._core_color); gc2.setAlpha(0)
        glow.setColorAt(1, gc2)
        painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), R, R)

    def draw_crimson(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        """Crimson Core: compact high-energy reactor with rotating segments."""
        bg = QRadialGradient(cx, cy, max(w, h) * 0.75)
        bg.setColorAt(0, QColor(params["bg"]))
        bg.setColorAt(1, QColor("#010406"))
        painter.fillRect(0, 0, w, h, bg)
        self.draw_aura(painter, cx, cy, R, self._core_color, params.get("layers", 4))
        self.draw_depth_rings(painter, cx, cy, R, self._core_color, params.get("rings", 4), self._a1)
        self.draw_particles(painter, cx, cy, R, self._core_color, params.get("particles", 20), params.get("speed", 1.3), params.get("inward", False))
        primary = QColor(self._core_color)
        secondary = QColor(primary)
        secondary.setAlpha(150)
        tertiary = QColor(255, 100, 100)
        tertiary.setAlpha(100)

        # Heavy mechanical reactor layers (4 layers)
        for layer in range(4):
            r = R * (1.0 - layer * 0.18)
            pen = QPen(primary, 2 if layer == 0 else 1)
            painter.setPen(pen)
            painter.drawEllipse(QPointF(cx, cy), r, r)

        # Rotating energy segments (8 segments)
        for i in range(8):
            a = self._a1 * 2.2 + i * TAU / 8
            pen = QPen(primary, 3)
            painter.setPen(pen)
            painter.drawArc(QRectF(cx - R*0.85, cy - R*0.85, R*1.7, R*1.7),
                           int(a * 180/math.pi * 16), int(22 * 16))

        # Energy conduits (4 radial spokes)
        for i in range(4):
            a = self._a1 + i * TAU / 4
            pen = QPen(secondary, 1.8)
            painter.setPen(pen)
            painter.drawLine(QPointF(cx + math.cos(a) * R * 0.25, cy + math.sin(a) * R * 0.25),
                           QPointF(cx + math.cos(a) * R * 1.05, cy + math.sin(a) * R * 1.05))

        # Secondary rotating ring (counter-rotating)
        pen = QPen(tertiary, 1)
        pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawArc(QRectF(cx - R*0.6, cy - R*0.6, R*1.2, R*1.2),
                       int(self._a1 * 3 * 180/math.pi * 16), int(360 * 16))

        # Dense core - bright white-hot center
        glow = QRadialGradient(cx, cy, R * 0.55)
        gc = QColor(255, 255, 255); gc.setAlpha(230)
        glow.setColorAt(0, gc)
        gc_mid = QColor(self._core_color); gc_mid.setAlpha(210)
        glow.setColorAt(0.45, gc_mid)
        gc2 = QColor(self._core_color); gc2.setAlpha(0)
        glow.setColorAt(1, gc2)
        painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), R * 0.55, R * 0.55)

        # Outer energy containment ring
        pen = QPen(primary, 2)
        pen.setStyle(Qt.PenStyle.DashDotLine)
        painter.setPen(pen)
        painter.drawEllipse(QPointF(cx, cy), R * 1.25, R * 1.25)

        # Energy pulse flares between conduits
        for i in range(4):
            a = self._a1 * 1.5 + i * TAU / 4
            t = (self._elapsed * 3 + i * 0.8) % 1.0
            r_flare = R * (0.4 + 0.5 * t)
            x = cx + math.cos(a) * r_flare
            y = cy + math.sin(a) * r_flare
            flare_glow = QRadialGradient(x, y, R * 0.15)
            fc = QColor(primary); fc.setAlpha(int(150 * t))
            flare_glow.setColorAt(0, fc)
            fc2 = QColor(primary); fc2.setAlpha(0)
            flare_glow.setColorAt(1, fc2)
            painter.setBrush(flare_glow); painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(x, y), R * 0.15, R * 0.15)

    def draw_frost(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        """Frost Core: ice crystal symmetry with star-shaped rays."""
        bg = QRadialGradient(cx, cy, max(w, h) * 0.75)
        bg.setColorAt(0, QColor(params["bg"]))
        bg.setColorAt(1, QColor("#010406"))
        painter.fillRect(0, 0, w, h, bg)
        self.draw_aura(painter, cx, cy, R, self._core_color, params.get("layers", 3))
        self.draw_depth_rings(painter, cx, cy, R, self._core_color, params.get("rings", 4), self._a1)
        self.draw_particles(painter, cx, cy, R, self._core_color, params.get("particles", 16), params.get("speed", 1.0), params.get("inward", False))
        primary = QColor(self._core_color)
        # Star rays (12 + 6 secondary)
        for i in range(12):
            a = self._a1 * 0.3 + i * TAU / 12
            pen = QPen(primary, 1)
            painter.setPen(pen)
            painter.drawLine(QPointF(cx, cy), QPointF(cx + math.cos(a) * R * 1.4, cy + math.sin(a) * R * 1.4))
        for i in range(6):
            a = self._a1 * 0.5 + i * TAU / 6 + 0.3
            pen = QPen(primary, 0.5)
            painter.setPen(pen)
            painter.drawLine(QPointF(cx, cy), QPointF(cx + math.cos(a) * R * 1.0, cy + math.sin(a) * R * 1.0))
        # Hexagonal ice crystal layers
        for ring in range(1, 5):
            r = R * ring * 0.3
            pen = QPen(primary, 1)
            painter.setPen(pen)
            pts = []
            for i in range(6):
                a = self._a2 + i * TAU / 6 + ring * 0.05
                pts.append(QPointF(cx + math.cos(a) * r, cy + math.sin(a) * r))
            for i in range(6):
                painter.drawLine(pts[i], pts[(i+1)%6])
        # Ice fragments
        for i in range(8):
            a = self._a1 + i * TAU / 8
            r = R * 0.7
            x = cx + math.cos(a) * r
            y = cy + math.sin(a) * r
            pen = QPen(primary, 1)
            painter.setPen(pen)
            painter.drawEllipse(QPointF(x, y), 3, 3)
        # Core
        glow = QRadialGradient(cx, cy, R * 0.5)
        gc = QColor(self._core_color); gc.setAlpha(180)
        glow.setColorAt(0, gc)
        gc2 = QColor(self._core_color); gc2.setAlpha(0)
        glow.setColorAt(1, gc2)
        painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), R * 0.5, R * 0.5)

    def draw_sun(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        """Sun Core: radiating rays and coronal arcs."""
        bg = QRadialGradient(cx, cy, max(w, h) * 0.75)
        bg.setColorAt(0, QColor(params["bg"]))
        bg.setColorAt(1, QColor("#010406"))
        painter.fillRect(0, 0, w, h, bg)
        self.draw_aura(painter, cx, cy, R, self._core_color, params.get("layers", 5))
        self.draw_depth_rings(painter, cx, cy, R, self._core_color, params.get("rings", 8), self._a1)
        self.draw_particles(painter, cx, cy, R, self._core_color, params.get("particles", 32), params.get("speed", 1.4), params.get("inward", False))
        primary = QColor(self._core_color)
        white = QColor(255, 255, 255)
        white.setAlpha(200)
        gold_light = QColor(255, 220, 120)
        gold_light.setAlpha(150)
        for i in range(16):
            a = self._a1 * 0.2 + i * TAU / 16
            pen = QPen(primary, 2)
            painter.setPen(pen)
            painter.drawLine(QPointF(cx + math.cos(a) * R * 0.3, cy + math.sin(a) * R * 0.3),
                           QPointF(cx + math.cos(a) * R * 1.6, cy + math.sin(a) * R * 1.6))
        for i in range(8):
            a = self._a1 * 0.4 + i * TAU / 8 + 0.2
            pen = QPen(primary, 1)
            painter.setPen(pen)
            painter.drawLine(QPointF(cx + math.cos(a) * R * 0.5, cy + math.sin(a) * R * 0.5),
                           QPointF(cx + math.cos(a) * R * 1.3, cy + math.sin(a) * R * 1.3))
        # Multiple corona rings
        for r in [0.7, 1.0, 1.35, 1.7, 2.05]:
            pen = QPen(primary, 1.2)
            painter.setPen(pen)
            painter.drawEllipse(QPointF(cx, cy), R * r, R * r)

        # Radiating sun rays (24 main + 12 secondary)
        for i in range(24):
            a = self._a1 * 0.15 + i * TAU / 24
            pen = QPen(primary, 2)
            painter.setPen(pen)
            painter.drawLine(QPointF(cx + math.cos(a) * R * 0.25, cy + math.sin(a) * R * 0.25),
                           QPointF(cx + math.cos(a) * R * 1.55, cy + math.sin(a) * R * 1.55))
        for i in range(12):
            a = self._a1 * 0.4 + i * TAU / 12 + TAU / 48
            pen = QPen(gold_light, 1)
            painter.setPen(pen)
            painter.drawLine(QPointF(cx + math.cos(a) * R * 0.4, cy + math.sin(a) * R * 0.4),
                           QPointF(cx + math.cos(a) * R * 1.25, cy + math.sin(a) * R * 1.25))

        # Plasma flame tongues
        for i in range(12):
            a = self._a1 * 0.35 + i * TAU / 12
            r_start = R * 0.9
            r_end = R * 1.45
            x1 = cx + math.cos(a) * r_start
            y1 = cy + math.sin(a) * r_start
            x2 = cx + math.cos(a + math.sin(self._elapsed * 2 + i) * 0.15) * r_end
            y2 = cy + math.sin(a + math.sin(self._elapsed * 2 + i) * 0.15) * r_end
            pen = QPen(gold_light, 2)
            painter.setPen(pen)
            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
            # Flame glow
            glow = QRadialGradient(x2, y2, R * 0.2)
            gc = QColor(primary); gc.setAlpha(80)
            glow.setColorAt(0, gc)
            gc2 = QColor(primary); gc2.setAlpha(0)
            glow.setColorAt(1, gc2)
            painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(x2, y2), R * 0.2, R * 0.2)

        # Core - bright white-hot center with golden edge
        glow = QRadialGradient(cx, cy, R * 0.95)
        gc = QColor(255, 255, 255); gc.setAlpha(230)
        glow.setColorAt(0, gc)
        gc_mid = QColor(self._core_color); gc_mid.setAlpha(210)
        glow.setColorAt(0.45, gc_mid)
        gc2 = QColor(self._core_color); gc2.setAlpha(0)
        glow.setColorAt(1, gc2)
        painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), R * 0.95, R * 0.95)

        # Inner sunspot detail
        spot = QRadialGradient(cx, cy, R * 0.4)
        sp = QColor(160, 100, 20); sp.setAlpha(140)
        spot.setColorAt(0, sp)
        sp2 = QColor(self._core_color); sp2.setAlpha(0)
        spot.setColorAt(1, sp2)
        painter.setBrush(spot); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), R * 0.4, R * 0.4)

        # Secondary rotating flame ring
        for i in range(8):
            a = self._a1 * 0.5 + i * TAU / 8
            r = R * 1.25
            x = cx + math.cos(a) * r
            y = cy + math.sin(a) * r
            glow = QRadialGradient(x, y, R * 0.22)
            gc = QColor(primary); gc.setAlpha(100)
            glow.setColorAt(0, gc)
            gc2 = QColor(primary); gc2.setAlpha(0)
            glow.setColorAt(1, gc2)
            painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(x, y), R * 0.22, R * 0.22)

    def draw_void(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        """Void Core: dark center with inward-pulling particles and distorted rings."""
        bg = QRadialGradient(cx, cy, max(w, h) * 0.75)
        bg.setColorAt(0, QColor(params["bg"]))
        bg.setColorAt(1, QColor("#010406"))
        painter.fillRect(0, 0, w, h, bg)
        self.draw_aura(painter, cx, cy, R, self._core_color, params.get("layers", 4))
        self.draw_depth_rings(painter, cx, cy, R, self._core_color, params.get("rings", 2), self._a1)
        self.draw_particles(painter, cx, cy, R, self._core_color, params.get("particles", 28), params.get("speed", 0.7), params.get("inward", True))
        primary = QColor(self._core_color)
        white = QColor(255, 255, 255)
        white.setAlpha(100)

        # Distorted accretion rings (9 layers with varying eccentricity)
        for i in range(9):
            r = R * (1.0 - i * 0.10)
            pen = QPen(primary, 1.2)
            painter.setPen(pen)
            painter.drawEllipse(QPointF(cx, cy), r, r * (0.75 + 0.25 * math.sin(self._elapsed + i * 0.8)))

        # Gravitational distortion lines radiating inward
        for i in range(16):
            a = self._a2 + i * TAU / 16
            pen = QPen(primary, 0.6)
            painter.setPen(pen)
            r1 = R * 0.2
            r2 = R * 1.3
            painter.drawLine(QPointF(cx + math.cos(a) * r1, cy + math.sin(a) * r1),
                           QPointF(cx + math.cos(a) * r2, cy + math.sin(a) * r2))

        # Secondary distortion ring
        pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), 80), 0.8)
        pen.setStyle(Qt.PenStyle.DotLine)
        painter.setPen(pen)
        painter.drawEllipse(QPointF(cx, cy), R * 1.1, R * 0.9)

        # Inward particles (3 layers, different speeds)
        for layer in range(3):
            for i in range(12):
                a = self._a2 + i * TAU / 12 + layer * 0.5
                t = (self._elapsed * 0.4 + i * 0.08 + layer * 0.3) % 1.0
                r = R * (0.15 + 0.85 * (1.0 - t))
                x = cx + math.cos(a) * r
                y = cy + math.sin(a) * r
                size = 1 + layer
                alpha = int(200 * (1.0 - t))
                c = QColor(self._core_color)
                c.setAlpha(max(20, alpha))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(c)
                painter.drawEllipse(QPointF(x, y), size, size)

        # Dark center - deepest point
        glow = QRadialGradient(cx, cy, R * 0.45)
        gc = QColor(self._core_color); gc.setAlpha(60)
        glow.setColorAt(0, gc)
        gc2 = QColor(self._core_color); gc2.setAlpha(0)
        glow.setColorAt(1, gc2)
        painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), R * 0.45, R * 0.45)

        # Outer energy halo
        pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), 100), 1)
        pen.setStyle(Qt.PenStyle.DashDotLine)
        painter.setPen(pen)
        painter.drawEllipse(QPointF(cx, cy), R * 1.25, R * 1.25)

    def draw_neural(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        pen = QPen(primary, 0.5)
        pen.setStyle(Qt.PenStyle.DotLine)
        painter.setPen(pen)
        painter.drawEllipse(QPointF(cx, cy), R * 1.1, R * 0.9)

    def draw_neural(self, painter, w, h, cx, cy, R, level, think, speak, listen, pulse, params):
        """Neural Core: network nodes, energy channels, data pulses."""
        bg = QRadialGradient(cx, cy, max(w, h) * 0.75)
        bg.setColorAt(0, QColor(params["bg"]))
        bg.setColorAt(1, QColor("#010406"))
        painter.fillRect(0, 0, w, h, bg)
        self.draw_aura(painter, cx, cy, R, self._core_color, params.get("layers", 3))
        self.draw_depth_rings(painter, cx, cy, R, self._core_color, params.get("rings", 4), self._a1)
        self.draw_particles(painter, cx, cy, R, self._core_color, params.get("particles", 16), params.get("speed", 1.0), params.get("inward", False))
        primary = QColor(self._core_color)
        # Network nodes (12 nodes in 2 rings + 4 inner)
        nodes = []
        for i in range(8):
            a = self._a1 + i * TAU / 8
            r = R * 0.8
            nodes.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
        for i in range(4):
            a = self._a1 * 0.5 + i * TAU / 4
            r = R * 0.4
            nodes.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
        # Outer connections
        for i in range(8):
            for j in range(i+1, 8):
                if (i + j) % 3 == 0:
                    pen = QPen(primary, 1)
                    painter.setPen(pen)
                    painter.drawLine(QPointF(*nodes[i]), QPointF(*nodes[j]))
        # Inner connections
        for i in range(8, 12):
            for j in range(8):
                if (i + j) % 4 == 0:
                    pen = QPen(primary, 0.5)
                    painter.setPen(pen)
                    painter.drawLine(QPointF(*nodes[i]), QPointF(*nodes[j]))
        # Cross connections (inner to inner)
        for i in range(8, 12):
            for j in range(i+1, 12):
                pen = QPen(primary, 0.5)
                painter.setPen(pen)
                painter.drawLine(QPointF(*nodes[i]), QPointF(*nodes[j]))
        # Data pulses
        for i, (x, y) in enumerate(nodes):
            pulse_pos = (self._elapsed * 0.5 + i * 0.1) % 1.0
            r = R * 0.08 * (0.5 + 0.5 * pulse_pos)
            glow = QRadialGradient(x, y, r * 2)
            gc = QColor(self._core_color); gc.setAlpha(int(200 * pulse_pos))
            glow.setColorAt(0, gc)
            gc2 = QColor(self._core_color); gc2.setAlpha(0)
            glow.setColorAt(1, gc2)
            painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(x, y), r * 2, r * 2)
        # Energy flow along connections (animated dots)
        for i in range(8):
            if (i + (i+1)) % 3 == 0:
                j = (i + 3) % 8
                t = (self._elapsed * 0.8 + i * 0.2) % 1.0
                x = nodes[i][0] * (1-t) + nodes[j][0] * t
                y = nodes[i][1] * (1-t) + nodes[j][1] * t
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(self._core_color))
                painter.drawEllipse(QPointF(x, y), 2, 2)
        # Central core
        glow = QRadialGradient(cx, cy, R * 0.3)
        gc = QColor(self._core_color); gc.setAlpha(255)
        glow.setColorAt(0, gc)
        gc2 = QColor(self._core_color); gc2.setAlpha(0)
        glow.setColorAt(0.5, gc2)
        painter.setBrush(glow); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), R * 0.3, R * 0.3)

    def enterEvent(self, event):
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def draw_aura(self, painter, cx, cy, R, color_hex, layers=7):
        """Draw a large cinematic multi-layer additive aura around the core."""
        for i in range(layers):
            r = R * (2.0 + i * 1.2)
            glow = QRadialGradient(cx, cy, r)
            c = QColor(color_hex)
            c.setAlpha(int((0.18 - i * 0.025) * 255))
            glow.setColorAt(0, c)
            c2 = QColor(color_hex)
            c2.setAlpha(0)
            glow.setColorAt(0.5, c2)
            glow.setColorAt(1, c2)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
            painter.setBrush(glow)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(cx, cy), r, r)
        # Inner bright core glow
        inner_glow = QRadialGradient(cx, cy, R * 1.5)
        c = QColor(color_hex)
        c.setAlpha(200)
        inner_glow.setColorAt(0, c)
        c2 = QColor(color_hex)
        c2.setAlpha(0)
        inner_glow.setColorAt(0.4, c2)
        inner_glow.setColorAt(1, c2)
        painter.setBrush(inner_glow)
        painter.drawEllipse(QPointF(cx, cy), R * 1.5, R * 1.5)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

    def draw_depth_rings(self, painter, cx, cy, R, color_hex, count=5, rotation=0.0):
        """Draw concentric depth rings with metallic shading."""
        for i in range(count):
            r = R * (0.3 + i * 0.15)
            pen = QPen(QColor(0, 0, 0, 80), 3)
            painter.setPen(pen)
            painter.drawEllipse(QPointF(cx + 2, cy + 2), r, r)
            pen = QPen(QColor(color_hex), 1.5)
            painter.setPen(pen)
            painter.drawEllipse(QPointF(cx, cy), r, r)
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
