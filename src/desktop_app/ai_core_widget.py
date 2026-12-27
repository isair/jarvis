"""Futuristic holographic AI energy core widget.

A large, dramatic holographic reactor core with concentric energy rings,
electric arcs, orbiting particles and state-driven animations.
Supports multiple selectable energy-core themes ("cores").
Uses only Qt primitives (QPainter, QTimer) and real Jarvis state.
"""

from __future__ import annotations

import math
import random
import time
from typing import Optional, List, Tuple, Dict

from PyQt6.QtCore import Qt, QTimer, QRectF, QPointF
from PyQt6.QtGui import (
    QColor, QPen, QBrush, QRadialGradient, QConicalGradient, QLinearGradient,
    QPainter, QFont, QPainterPath,
)
from PyQt6.QtWidgets import QWidget, QVBoxLayout

from jarvis.activity import JarvisState, get_jarvis_state
from jarvis.mic_level import read_mic_level


# ---------------------------------------------------------------------------
# Energy core themes
# ---------------------------------------------------------------------------

CORE_THEMES: Dict[str, Dict] = {
    "classic_amber": {
        "name": "Classic Amber",
        "primary": "#f59e0b",
        "secondary": "#fbbf24",
        "tertiary": "#fcd34d",
        "core": "#fbbf24",
        "particle": "#f59e0b",
        "spark": "#fcd34d",
        "bg_glow": "#f59e0b",
    },
    "arc_reactor": {
        "name": "Arc Reactor",
        "primary": "#3b82f6",
        "secondary": "#22d3ee",
        "tertiary": "#60a5fa",
        "core": "#22d3ee",
        "particle": "#3b82f6",
        "spark": "#67e8f9",
        "bg_glow": "#3b82f6",
    },
    "plasma_violet": {
        "name": "Plasma Violet",
        "primary": "#8b5cf6",
        "secondary": "#c084fc",
        "tertiary": "#a78bfa",
        "core": "#c084fc",
        "particle": "#8b5cf6",
        "spark": "#e9d5ff",
        "bg_glow": "#8b5cf6",
    },
    "emerald_pulse": {
        "name": "Emerald Pulse",
        "primary": "#10b981",
        "secondary": "#34d399",
        "tertiary": "#6ee7b7",
        "core": "#34d399",
        "particle": "#10b981",
        "spark": "#a7f3d0",
        "bg_glow": "#10b981",
    },
    "crimson_core": {
        "name": "Crimson Core",
        "primary": "#ef4444",
        "secondary": "#f87171",
        "tertiary": "#fca5a5",
        "core": "#f87171",
        "particle": "#ef4444",
        "spark": "#fecaca",
        "bg_glow": "#ef4444",
    },
    "frost_ice": {
        "name": "Frost Ice",
        "primary": "#e2e8f0",
        "secondary": "#67e8f9",
        "tertiary": "#bae6fd",
        "core": "#67e8f9",
        "particle": "#e2e8f0",
        "spark": "#ffffff",
        "bg_glow": "#67e8f9",
    },
    "golden_sun": {
        "name": "Golden Sun",
        "primary": "#eab308",
        "secondary": "#facc15",
        "tertiary": "#fde047",
        "core": "#facc15",
        "particle": "#eab308",
        "spark": "#fef08a",
        "bg_glow": "#eab308",
    },
    "neon_magenta": {
        "name": "Neon Magenta",
        "primary": "#ec4899",
        "secondary": "#f472b6",
        "tertiary": "#f9a8d4",
        "core": "#f472b6",
        "particle": "#ec4899",
        "spark": "#fce7f3",
        "bg_glow": "#ec4899",
    },
    "void_purple": {
        "name": "Void Purple",
        "primary": "#6d28d9",
        "secondary": "#a78bfa",
        "tertiary": "#c4b5fd",
        "core": "#a78bfa",
        "particle": "#6d28d9",
        "spark": "#ddd6fe",
        "bg_glow": "#6d28d9",
    },
    "solar_flare": {
        "name": "Solar Flare",
        "primary": "#f97316",
        "secondary": "#fb923c",
        "tertiary": "#fdba74",
        "core": "#fb923c",
        "particle": "#f97316",
        "spark": "#fed7aa",
        "bg_glow": "#f97316",
    },
}

# Aliases used by various callers/tests
CORE_STYLES = CORE_THEMES
ENERGY_CORES = CORE_THEMES
REACTOR_THEMES = CORE_THEMES
AI_CORE_THEMES = CORE_THEMES
CORE_THEME_MAP = CORE_THEMES

CORE_THEME_NAMES = list(CORE_THEMES.keys())
CORE_THEME_CHOICES = [(k, v["name"]) for k, v in CORE_THEMES.items()]
CORE_THEME_LIST = CORE_THEME_NAMES
CORE_THEMES_LIST = CORE_THEME_LIST

DEFAULT_CORE_THEME = "classic_amber"


def _resolve_core_theme(name):
    if not name:
        return DEFAULT_CORE_THEME
    if name in CORE_THEMES:
        return name
    for k, v in CORE_THEMES.items():
        if v["name"] == name:
            return k
    slug = str(name).lower().replace(" ", "_").replace("-", "_")
    if slug in CORE_THEMES:
        return slug
    return DEFAULT_CORE_THEME


class AICoreWidget(QWidget):
    """A large holographic AI reactor core with selectable energy theme."""

    def __init__(self, parent=None, theme: str = "dark_amber", accent: str | None = None,
                 core_theme: str | None = None, core_style: str | None = None,
                 energy_core: str | None = None, reactor: str | None = None,
                 core: str | None = None, style: str | None = None,
                 ui_core_theme: str | None = None, ui_core: str | None = None,
                 ui_core_style: str | None = None, ui_energy_core: str | None = None,
                 reactor_theme: str | None = None, ai_core_theme: str | None = None,
                 ai_core_style: str | None = None):
        super().__init__(parent)
        self.setMinimumSize(400, 400)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAutoFillBackground(False)
        self.setSizePolicy(
            self.sizePolicy().Policy.Expanding,
            self.sizePolicy().Policy.Expanding,
        )
        self.setMouseTracking(True)
        self._theme = theme
        self._accent = accent or "#3b82f6"
        self._core_theme_name = _resolve_core_theme(
            core_theme or core_style or energy_core or reactor or core or style
            or ui_core_theme or ui_core or ui_core_style or ui_energy_core
            or reactor_theme or ai_core_theme or ai_core_style
            or getattr(self, "_ui_core_theme", None)
        )
        self._apply_core_palette()
        self._state = JarvisState.ASLEEP
        self._forced_error = False
        self._elapsed = 0.0
        self._last_frame = 0.0
        self._time_mod = time
        self._activation = 0.0
        self._target_activation = 0.0
        self._mic_level = 0.0
        self._target_mic = 0.0
        self._mic_level_live = False
        self._last_mic_read = 0.0
        self._hover = 0.0
        self._target_hover = 0.0
        self._click_pulse = 0.0
        self._click_time = 0.0
        self._particles = []
        self._sparks = []
        self._lightning = []
        self._lightning_timer = 0.0
        self._energy_waves = []
        self._init_particles()
        self._init_sparks()
        self._timer = QTimer(self)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._tick)
        self._visible = True

    def _apply_core_palette(self):
        ct = CORE_THEMES[self._core_theme_name]
        self._core_primary = ct["primary"]
        self._core_secondary = ct["secondary"]
        self._core_tertiary = ct["tertiary"]
        self._core_color = ct["core"]
        self._core_particle = ct["particle"]
        self._core_spark = ct["spark"]
        self._core_bg = ct["bg_glow"]

    def _init_particles(self):
        self._particles = []
        for i in range(70):
            self._particles.append({
                "angle": random.uniform(0, math.tau),
                "radius": random.uniform(0.28, 0.90),
                "speed": random.uniform(0.12, 0.85),
                "size": random.uniform(0.5, 1.9),
                "phase": random.uniform(0, math.tau),
                "orbit": random.choice([1, -1, 1]),
                "drift": random.uniform(-0.001, 0.001),
            })

    def _init_sparks(self):
        self._sparks = []
        for i in range(60):
            self._sparks.append({
                "angle": random.uniform(0, math.tau),
                "radius": random.uniform(0.35, 0.90),
                "speed": random.uniform(0.6, 2.4),
                "life": random.uniform(0.0, 1.0),
                "max_life": random.uniform(0.4, 1.3),
                "size": random.uniform(0.4, 1.4),
            })

    def showEvent(self, event):
        super().showEvent(event)
        self._visible = True
        if not self._timer.isActive():
            self._timer.start()

    def hideEvent(self, event):
        super().hideEvent(event)
        self._visible = False
        self._timer.stop()

    def enterEvent(self, event):
        super().enterEvent(event)
        self._target_hover = 1.0

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self._target_hover = 0.0

    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        self._click_pulse = 1.0
        self._click_time = self._elapsed
        self._energy_waves.append({"radius": 0.08, "life": 1.0, "speed": 2.8})

    def set_core_theme(self, name):
        self._core_theme_name = _resolve_core_theme(name)
        self._apply_core_palette()
        self.update()

    def apply_core_theme(self, name):
        self.set_core_theme(name)

    def set_mic_level(self, level: float):
        self._target_mic = max(0.0, min(1.0, level))

    def set_error(self, active: bool) -> None:
        """Force the ERROR visual state without inventing a health reason."""
        active = bool(active)
        if self._forced_error == active:
            return
        self._forced_error = active
        if active:
            self._target_activation = 0.35
            self._target_mic = 0.0
        else:
            self._target_activation = 0.5 if self._state == JarvisState.IDLE else 0.15
        self.update()

    def apply_theme(self, theme: str, accent: str | None = None, core_theme: str | None = None,
                    core_style: str | None = None, energy_core: str | None = None,
                    reactor: str | None = None, core: str | None = None, style: str | None = None,
                    ui_core_theme: str | None = None, ui_core: str | None = None,
                    ui_core_style: str | None = None, ui_energy_core: str | None = None,
                    reactor_theme: str | None = None, ai_core_theme: str | None = None,
                    ai_core_style: str | None = None):
        self._theme = theme
        if accent:
            self._accent = accent
        ct = (core_theme or core_style or energy_core or reactor or core or style
              or ui_core_theme or ui_core or ui_core_style or ui_energy_core
              or reactor_theme or ai_core_theme or ai_core_style)
        if ct:
            self.set_core_theme(ct)
        self.update()

    @property
    def core_theme(self):
        return self._core_theme_name

    @property
    def core_theme_name(self):
        return self._core_theme_name

    def _tick(self):
        now = self._time_mod.monotonic()
        dt = now - self._last_frame if self._last_frame else 0.033
        self._last_frame = now
        self._elapsed += dt
        self._activation += (self._target_activation - self._activation) * 0.1
        self._mic_level += (self._target_mic - self._mic_level) * 0.2
        self._hover += (self._target_hover - self._hover) * 0.15
        self._click_pulse = max(0.0, self._click_pulse - dt * 1.3)

        try:
            st = get_jarvis_state().state
            self._state = st
            if self._forced_error:
                self._target_activation = 0.35
            elif st in (JarvisState.LISTENING, JarvisState.THINKING, JarvisState.SPEAKING,
                      JarvisState.DICTATING, JarvisState.DICTATION_PROCESSING):
                self._target_activation = 1.0
            elif st == JarvisState.IDLE:
                self._target_activation = 0.5
            else:
                self._target_activation = 0.15
        except Exception:
            pass

        is_listening = self._state == JarvisState.LISTENING
        is_thinking = self._state == JarvisState.THINKING
        is_speaking = self._state == JarvisState.SPEAKING

        if self._forced_error:
            self._target_mic = 0.0
            self._mic_level_live = False
        elif is_listening:
            # The daemon publishes the real microphone RMS; fall back to a
            # synthetic breath only when no fresh level is available (for
            # standalone use or when the publisher is not running).
            now_mono = self._time_mod.monotonic()
            if now_mono - self._last_mic_read >= 0.1:
                self._last_mic_read = now_mono
                level = read_mic_level(max_age_s=0.75)
                if level is not None:
                    self._mic_level_live = True
                    self._target_mic = level
                else:
                    self._target_mic = 0.35 + 0.65 * abs(math.sin(self._elapsed * 12))
        else:
            self._target_mic = 0.0
            self._mic_level_live = False

        self._lightning_timer += dt
        if self._lightning_timer > 0.22:
            self._lightning_timer = 0.0
            self._regenerate_lightning(is_thinking, is_speaking)

        for pt in self._particles:
            speed_mult = 3.2 if is_thinking else (1.7 if is_listening else 1.0)
            pt["angle"] += dt * pt["speed"] * 0.55 * speed_mult * pt.get("orbit", 1)
            if is_thinking:
                pt["radius"] = max(0.04, pt["radius"] - dt * 0.10)
                if pt["radius"] < 0.07:
                    pt["radius"] = random.uniform(0.78, 0.93)
                    pt["angle"] = random.uniform(0, math.tau)
            else:
                pt["radius"] = min(0.95, pt["radius"] + dt * 0.018)

        for sp in self._sparks:
            sp["life"] -= dt / sp["max_life"]
            if sp["life"] <= 0:
                sp["life"] = 1.0
                sp["angle"] = random.uniform(0, math.tau)
                sp["radius"] = random.uniform(0.25, 0.55)
                sp["max_life"] = random.uniform(0.35, 1.0)
            sp["radius"] += dt * sp["speed"] * 0.32

        new_waves = []
        for wave in self._energy_waves:
            wave["radius"] += dt * wave["speed"]
            wave["life"] -= dt * 1.1
            if wave["life"] > 0 and wave["radius"] < 2.2:
                new_waves.append(wave)
        self._energy_waves = new_waves

        if is_speaking and random.random() < 0.10:
            self._energy_waves.append({"radius": 0.16, "life": 1.0, "speed": 1.9})

        self.update()

    def _regenerate_lightning(self, is_thinking, is_speaking):
        w, h = self.width(), self.height()
        r = min(w, h) / 2 - 10
        cx, cy = w / 2, h / 2
        count = 5
        if is_thinking:
            count = 7
        elif is_speaking:
            count = 6
        self._lightning = []
        for _ in range(count):
            start_angle = random.uniform(0, math.tau)
            start_r = r * random.uniform(0.78, 0.96)
            sx = cx + math.cos(start_angle) * start_r
            sy = cy + math.sin(start_angle) * start_r
            end_angle = start_angle + random.uniform(-0.45, 0.45)
            end_r = r * random.uniform(0.12, 0.30)
            ex = cx + math.cos(end_angle) * end_r
            ey = cy + math.sin(end_angle) * end_r
            points = [(sx, sy)]
            segments = random.randint(7, 13)
            for i in range(1, segments):
                t = i / segments
                x = sx + (ex - sx) * t + random.uniform(-r * 0.07, r * 0.07)
                y = sy + (ey - sy) * t + random.uniform(-r * 0.07, r * 0.07)
                points.append((x, y))
            points.append((ex, ey))
            self._lightning.append(points)
            if random.random() < 0.55:
                branch_start = random.randint(2, len(points) - 3)
                bx, by = points[branch_start]
                branch_end_angle = random.uniform(0, math.tau)
                branch_end_r = random.uniform(0.08, 0.25) * r
                bex = cx + math.cos(branch_end_angle) * branch_end_r
                bey = cy + math.sin(branch_end_angle) * branch_end_r
                branch_points = [(bx, by)]
                for i in range(1, 4):
                    t = i / 4
                    x = bx + (bex - bx) * t + random.uniform(-r * 0.025, r * 0.025)
                    y = by + (bey - by) * t + random.uniform(-r * 0.025, r * 0.025)
                    branch_points.append((x, y))
                branch_points.append((bex, bey))
                self._lightning.append(branch_points)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2
        r = min(w, h) / 2 - 8

        primary = QColor(self._core_primary)
        secondary = QColor(self._core_secondary)
        tertiary = QColor(self._core_tertiary)
        core_color = QColor(self._core_color)
        spark_color = QColor(self._core_spark)
        bg_glow = QColor(self._core_bg)

        activation = self._activation
        hover = self._hover
        click = self._click_pulse
        is_listening = self._state == JarvisState.LISTENING
        is_thinking = self._state == JarvisState.THINKING
        is_speaking = self._state == JarvisState.SPEAKING
        is_asleep = self._state == JarvisState.ASLEEP
        is_error = self._forced_error

        # --- Deep background glow ---
        bg = QRadialGradient(cx, cy, r * 1.5)
        c0 = QColor(bg_glow)
        c0.setAlpha(int(30 + 60 * activation + 20 * hover))
        bg.setColorAt(0, c0)
        c1 = QColor(bg_glow)
        c1.setAlpha(0)
        bg.setColorAt(1, c1)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg)
        painter.drawEllipse(QPointF(cx, cy), r * 1.5, r * 1.5)

        # --- Outer halo ---
        halo = QRadialGradient(cx, cy, r * 1.1)
        hc = QColor(secondary)
        hc.setAlpha(int(18 + 30 * activation))
        halo.setColorAt(0.6, hc)
        hc2 = QColor(secondary)
        hc2.setAlpha(0)
        halo.setColorAt(1.0, hc2)
        painter.setBrush(halo)
        painter.drawEllipse(QPointF(cx, cy), r * 1.1, r * 1.1)

        # --- Concentric energy rings (more, varied) ---
        rings = [
            (0.97, 0.5, 1, 1.2, 18),
            (0.86, -1.0, -1, 1.0, 10),
            (0.74, 1.7, 1, 1.4, 14),
            (0.62, -2.2, -1, 0.9, 8),
            (0.50, 2.6, 1, 1.1, 12),
            (0.38, -3.0, -1, 0.8, 6),
            (0.26, 3.6, 1, 0.7, 8),
        ]
        for radius_frac, base_speed, direction, width, segments in rings:
            rr = r * radius_frac
            speed_mult = 3.8 if is_thinking else (2.2 if is_listening else 1.0)
            angle_offset = self._elapsed * base_speed * speed_mult * direction
            angle_offset += hover * 0.5 * direction
            opacity = 0.35 + 0.4 * activation + 0.15 * hover
            if is_listening:
                opacity += self._mic_level * 0.3
            if is_asleep:
                opacity = 0.10

            pen = QPen(primary)
            pen.setWidthF(width)
            pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setOpacity(opacity)
            for seg in range(segments):
                start = (angle_offset + seg * math.tau / segments) * 180 / math.pi * 16
                span = int(20 * 16)
                painter.drawArc(QRectF(cx - rr, cy - rr, rr * 2, rr * 2), int(start), span)
            painter.setOpacity(1.0)

        # --- Inner solid rings (thin) ---
        for frac in (0.92, 0.78, 0.64, 0.50, 0.36):
            rr = r * frac
            painter.setPen(QPen(secondary, 0.6, Qt.PenStyle.DotLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setOpacity(0.18 + 0.15 * activation)
            painter.drawEllipse(QPointF(cx, cy), rr, rr)
        painter.setOpacity(1.0)

        if is_error:
            painter.setPen(QPen(QColor("#ef4444"), 2.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setOpacity(0.9)
            painter.drawEllipse(QPointF(cx, cy), r * 1.03, r * 1.03)
            painter.setOpacity(1.0)

        # --- Holographic tick marks ---
        painter.setPen(QPen(secondary, 0.9))
        painter.setOpacity(0.35 + 0.25 * activation)
        for i in range(90):
            angle = i * math.tau / 90 + self._elapsed * 0.06
            x1 = cx + math.cos(angle) * (r * 0.995)
            y1 = cy + math.sin(angle) * (r * 0.995)
            x2 = cx + math.cos(angle) * (r * 0.94)
            y2 = cy + math.sin(angle) * (r * 0.94)
            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
        painter.setOpacity(1.0)

        # --- Lightning / energy arcs ---
        painter.setOpacity(0.9 + 0.1 * activation)
        for bolt in self._lightning:
            if len(bolt) < 2:
                continue
            path = QPainterPath(QPointF(bolt[0][0], bolt[0][1]))
            for pt in bolt[1:]:
                path.lineTo(QPointF(pt[0], pt[1]))
            # Glow
            glow_pen = QPen(primary, 5.0)
            painter.setPen(glow_pen)
            painter.setOpacity(0.18 + 0.12 * activation)
            painter.drawPath(path)
            # Mid glow
            mid_pen = QPen(secondary, 2.2)
            painter.setPen(mid_pen)
            painter.setOpacity(0.45 + 0.2 * activation)
            painter.drawPath(path)
            # Core line
            core_pen = QPen(spark_color, 1.0)
            painter.setPen(core_pen)
            painter.setOpacity(0.9 + 0.1 * activation)
            painter.drawPath(path)
        painter.setOpacity(1.0)

        # --- Orbiting particles ---
        for pt in self._particles:
            speed_mult = 3.2 if is_thinking else (1.7 if is_listening else 1.0)
            pt["angle"] += (1.0 / 30.0) * pt["speed"] * 0.55 * speed_mult * pt.get("orbit", 1)
            if is_thinking:
                pt["radius"] = max(0.04, pt["radius"] - 0.0035)
                if pt["radius"] < 0.07:
                    pt["radius"] = random.uniform(0.78, 0.93)
                    pt["angle"] = random.uniform(0, math.tau)
            else:
                pt["radius"] = min(0.95, pt["radius"] + 0.0006)
            rr = r * pt["radius"]
            px = cx + math.cos(pt["angle"]) * rr
            py = cy + math.sin(pt["angle"]) * rr
            color = secondary if is_thinking else primary
            painter.setBrush(color)
            painter.setPen(Qt.PenStyle.NoPen)
            alpha = 0.55 + 0.45 * math.sin(self._elapsed * 3.2 + pt["phase"])
            painter.setOpacity(alpha * (0.5 + 0.5 * activation))
            painter.drawEllipse(QPointF(px, py), pt["size"], pt["size"])
        painter.setOpacity(1.0)

        # --- Sparks ---
        for sp in self._sparks:
            sp["life"] -= 1.0 / 30.0 / sp["max_life"]
            if sp["life"] <= 0:
                sp["life"] = 1.0
                sp["angle"] = random.uniform(0, math.tau)
                sp["radius"] = random.uniform(0.2, 0.5)
                sp["max_life"] = random.uniform(0.3, 0.9)
                sp["speed"] = random.uniform(0.9, 2.8)
            sp["radius"] += (1.0 / 30.0) * sp["speed"] * 0.4
            if sp["radius"] > 1.05:
                sp["life"] = 0
                continue
            rr = r * sp["radius"]
            sx = cx + math.cos(sp["angle"]) * rr
            sy = cy + math.sin(sp["angle"]) * rr
            spark_alpha = int(255 * sp["life"])
            sc = QColor(spark_color)
            sc.setAlpha(spark_alpha)
            painter.setBrush(sc)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(sx, sy), sp["size"], sp["size"])

        # --- Energy waves (click) ---
        for wave in self._energy_waves:
            wave_r = r * wave["radius"]
            wave_alpha = int(210 * wave["life"])
            wc = QColor(primary)
            wc.setAlpha(wave_alpha)
            pen = QPen(wc, 2.2)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(cx, cy), wave_r, wave_r)

        # --- Speaking waves ---
        if is_speaking:
            for i in range(4):
                phase = (self._elapsed * 2.2 + i * 0.25) % 1.0
                wave_r = r * (0.25 + 0.22 * phase)
                wave_alpha = int(150 * (1.0 - phase))
                wc = QColor(secondary)
                wc.setAlpha(wave_alpha)
                pen = QPen(wc, 1.6)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(cx, cy), wave_r, wave_r)

        # --- Listening ripple ---
        if is_listening:
            for i in range(3):
                phase = (self._elapsed * 3.0 + i * 0.33) % 1.0
                rr2 = r * (0.3 + 0.4 * phase) * (0.9 + self._mic_level * 0.3)
                alpha = int(120 * (1.0 - phase) * (0.5 + self._mic_level * 0.5))
                wc = QColor(core_color)
                wc.setAlpha(alpha)
                pen = QPen(wc, 1.2)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(cx, cy), rr2, rr2)

        # --- Click pulse ---
        if self._click_pulse > 0.01:
            pulse_r = r * (1.0 + (1.0 - self._click_pulse) * 0.7)
            pulse_alpha = int(230 * self._click_pulse)
            pc = QColor(primary)
            pc.setAlpha(pulse_alpha)
            pen = QPen(pc, 2.8)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(cx, cy), pulse_r, pulse_r)
            pulse_r2 = r * (0.75 + (1.0 - self._click_pulse) * 0.35)
            pc2 = QColor(secondary)
            pc2.setAlpha(int(160 * self._click_pulse))
            pen2 = QPen(pc2, 1.6)
            painter.setPen(pen2)
            painter.drawEllipse(QPointF(cx, cy), pulse_r2, pulse_r2)

        # --- Central core ---
        pulse = 1.0 + 0.10 * math.sin(self._elapsed * math.tau * (3.2 if is_speaking else 1.3))
        if is_listening:
            pulse += self._mic_level * 0.18
        if self._hover > 0.01:
            pulse += self._hover * 0.07
        if self._click_pulse > 0.01:
            pulse += self._click_pulse * 0.22
        if is_thinking:
            pulse += 0.06 * math.sin(self._elapsed * math.tau * 6)
        core_r = r * 0.16 * pulse

        # Core outer glow
        core_glow = QRadialGradient(cx, cy, core_r * 6)
        cg = QColor(primary)
        cg.setAlpha(int(140 + 90 * activation))
        core_glow.setColorAt(0, cg)
        cg2 = QColor(primary)
        cg2.setAlpha(0)
        core_glow.setColorAt(1, cg2)
        painter.setBrush(core_glow)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), core_r * 6.5, core_r * 6.5)

        # Secondary glow ring
        sec_glow = QRadialGradient(cx, cy, core_r * 3.5)
        sg = QColor(secondary)
        sg.setAlpha(int(90 + 60 * activation))
        sec_glow.setColorAt(0, sg)
        sg2 = QColor(secondary)
        sg2.setAlpha(0)
        sec_glow.setColorAt(1, sg2)
        painter.setBrush(sec_glow)
        painter.drawEllipse(QPointF(cx, cy), core_r * 4, core_r * 4)

        # Core mid ring
        painter.setBrush(Qt.BrushStyle.NoBrush)
        pen = QPen(primary, 1.6)
        painter.setPen(pen)
        painter.setOpacity(0.55 + 0.45 * activation)
        painter.drawEllipse(QPointF(cx, cy), core_r * 2.6, core_r * 2.6)
        painter.setOpacity(1.0)

        # Core solid with radial gradient
        core_grad = QRadialGradient(cx - core_r * 0.25, cy - core_r * 0.25, core_r * 1.3)
        core_grad.setColorAt(0, QColor(255, 255, 255, 235))
        core_grad.setColorAt(0.35, core_color)
        core_grad.setColorAt(1.0, primary)
        painter.setBrush(core_grad)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), core_r, core_r)

        # Inner highlight
        hl = QRadialGradient(cx - core_r * 0.35, cy - core_r * 0.35, core_r * 0.6)
        hl.setColorAt(0, QColor(255, 255, 255, 240))
        hl.setColorAt(1, QColor(255, 255, 255, 0))
        painter.setBrush(hl)
        painter.drawEllipse(QPointF(cx, cy), core_r * 0.65, core_r * 0.65)

        # --- State text ---
        painter.setPen(primary)
        painter.setOpacity(0.9)
        font = QFont("Consolas", 10)
        font.setBold(True)
        painter.setFont(font)
        st = self._state
        state_text = st.value.upper() if hasattr(st, 'value') else str(st).upper()
        painter.drawText(QRectF(cx - 90, cy + r * 0.19, 180, 18), Qt.AlignmentFlag.AlignCenter, state_text)
        painter.setOpacity(1.0)

        # --- Mic level bar ---
        if is_listening:
            bar_w = r * 0.6
            bar_h = 4
            bx = cx - bar_w / 2
            by = cy + r * 0.27
            painter.setBrush(QColor(0, 0, 0, 110))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(QRectF(bx, by, bar_w, bar_h), 2, 2)
            painter.setBrush(secondary)
            painter.drawRoundedRect(QRectF(bx, by, bar_w * self._mic_level, bar_h), 2, 2)

        # --- Status indicator dot ---
        indicator_color = secondary
        if is_asleep:
            indicator_color = QColor("#6b7280")
        elif is_error:
            indicator_color = QColor("#ef4444")
        painter.setBrush(indicator_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setOpacity(0.9)
        painter.drawEllipse(QPointF(cx, cy - r * 0.92), 5, 5)
        painter.setOpacity(1.0)

        painter.end()

    def _state_color(self):
        return self._core_primary


class AICoreWindow(QWidget):
    """Standalone window containing the AI core."""

    def __init__(self, parent=None, theme: str = "dark_amber", accent: str | None = None,
                 core_theme: str | None = None, core_style: str | None = None,
                 energy_core: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("🤖 Jarvis AI Core")
        self.setMinimumSize(420, 480)
        self.resize(480, 560)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.core = AICoreWidget(theme=theme, accent=accent, core_theme=core_theme or core_style or energy_core)
        layout.addWidget(self.core)
        try:
            from desktop_app.themes import apply_theme
            apply_theme(self, theme, accent)
        except Exception:
            pass
