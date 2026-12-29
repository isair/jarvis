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


from jarvis.core_themes import (
    AI_CORE_THEMES,
    CORE_STYLES,
    CORE_THEME_CHOICES,
    CORE_THEME_LIST,
    CORE_THEME_MAP,
    CORE_THEME_NAMES,
    CORE_THEMES,
    CORE_THEMES_LIST,
    DEFAULT_CORE_THEME,
    ENERGY_CORES,
    REACTOR_THEMES,
    resolve_core_theme as _resolve_core_theme,
)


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
        # HUD-only override: the main dashboard keeps using the global
        # JarvisState. The overlay process sets this while a PTT turn is
        # active so the original core renders the voice lifecycle without
        # changing the main interface's state source.
        self._hud_state_override = None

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
        if target in (JarvisState.LISTENING, JarvisState.THINKING,
                      JarvisState.SPEAKING, JarvisState.DICTATING,
                      JarvisState.DICTATION_PROCESSING):
            self._target_activation = 1.0
        elif target == JarvisState.IDLE:
            self._target_activation = 0.5
        else:
            self._target_activation = 0.15
        self.update()

    def clear_hud_state(self) -> None:
        """Return the core to the global activity state (used on hide)."""
        self._hud_state_override = None
        self._target_activation = 0.5 if self._state == JarvisState.IDLE else 0.15
        self.update()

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

        effective = self._hud_state_override
        try:
            st = get_jarvis_state().state
            if effective is not None:
                self._state = effective
            else:
                self._state = st
            state_for_activation = self._state
            if self._forced_error:
                self._target_activation = 0.35
            elif state_for_activation in (JarvisState.LISTENING, JarvisState.THINKING,
                                         JarvisState.SPEAKING, JarvisState.DICTATING,
                                         JarvisState.DICTATION_PROCESSING):
                self._target_activation = 1.0
            elif state_for_activation == JarvisState.IDLE:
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
            (0.98, 0.4, 1, 1.0, 24),
            (0.93, -0.9, -1, 0.9, 16),
            (0.87, 1.5, 1, 1.3, 20),
            (0.80, -2.0, -1, 0.8, 12),
            (0.73, 2.4, 1, 1.2, 18),
            (0.65, -2.8, -1, 0.7, 10),
            (0.56, 3.2, 1, 1.1, 16),
            (0.47, -3.6, -1, 0.6, 8),
            (0.38, 4.0, 1, 0.9, 14),
            (0.28, -4.4, -1, 0.5, 6),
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

        # Energy aura (large, layered)
        for aura_scale, aura_alpha in ((9.0, 0.06), (7.0, 0.10), (5.0, 0.16)):
            aura = QRadialGradient(cx, cy, core_r * aura_scale)
            ac = QColor(primary)
            ac.setAlpha(int(255 * aura_alpha * (0.4 + 0.6 * activation)))
            aura.setColorAt(0, ac)
            ac2 = QColor(primary)
            ac2.setAlpha(0)
            aura.setColorAt(1, ac2)
            painter.setBrush(aura)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(cx, cy), core_r * aura_scale, core_r * aura_scale)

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
        painter.drawEllipse(QPointF(cx, cy), core_r * 7.2, core_r * 7.2)

        # Transparent energy layers (concentric)
        for layer in (4.0, 3.0, 2.2):
            layer_grad = QRadialGradient(cx, cy, core_r * layer)
            lc = QColor(primary)
            lc.setAlpha(int(30 + 25 * activation))
            layer_grad.setColorAt(0, lc)
            lc2 = QColor(primary)
            lc2.setAlpha(0)
            layer_grad.setColorAt(1, lc2)
            painter.setBrush(layer_grad)
            painter.drawEllipse(QPointF(cx, cy), core_r * layer, core_r * layer)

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

        # Inner energy layer (flowing light)
        for i in range(3):
            layer_r = core_r * (1.4 + 0.3 * i)
            layer_alpha = int(60 + 40 * activation)
            layer_color = QColor(secondary)
            layer_color.setAlpha(layer_alpha)
            pen2 = QPen(layer_color, 0.8)
            painter.setPen(pen2)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setOpacity(0.4 + 0.3 * activation)
            painter.drawEllipse(QPointF(cx, cy), layer_r, layer_r)
        painter.setOpacity(1.0)

        # Rotating energy spokes
        for i in range(6):
            angle = self._elapsed * 1.2 + i * math.tau / 6
            sx = cx + math.cos(angle) * core_r * 3.0
            sy = cy + math.sin(angle) * core_r * 3.0
            ex = cx + math.cos(angle) * core_r * 5.0
            ey = cy + math.sin(angle) * core_r * 5.0
            spoke_color = QColor(primary)
            spoke_color.setAlpha(int(80 + 40 * activation))
            pen3 = QPen(spoke_color, 0.6)
            painter.setPen(pen3)
            painter.drawLine(QPointF(sx, sy), QPointF(ex, ey))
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
