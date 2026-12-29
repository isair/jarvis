"""RGB effects library for Jarvis peripheral lighting.

Defines effect configurations and helpers for PTT, thinking, speaking,
and idle effects. All effects use the Jarvis core base color as the
foundation, with brightness/intensity variations only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .openrgb_controller import RGBColor


@dataclass
class EffectDefinition:
    """A named RGB effect with OpenRGB-compatible parameters."""

    name: str
    duration: int = 0  # ms, 0 = infinite
    speed: int = 100
    intensity: int = 100
    palette: list[RGBColor] = field(default_factory=list)

    def to_dict(self, base_color: RGBColor) -> dict:
        """Convert to OpenRGB effect payload."""
        palette = self.palette if self.palette else [base_color]
        return {
            "name": self.name,
            "duration": self.duration,
            "speed": self.speed,
            "intensity": self.intensity,
            "palette": [{"r": c.r, "g": c.g, "b": c.b} for c in palette],
        }


# Effect definitions for each Jarvis state
# These use OpenRGB built-in effects where possible, with fallback to
# direct color (Solid) when effects aren't supported.

EFFECT_IDLE = EffectDefinition(
    name="Breathe",
    duration=0,
    speed=50,
    intensity=80,
    palette=[RGBColor(0, 0, 0)],  # Uses base color from state manager
)

EFFECT_LISTENING = EffectDefinition(
    name="Pulse",
    duration=0,
    speed=100,
    intensity=100,
    palette=[RGBColor(0, 0, 0)],
)

EFFECT_THINKING = EffectDefinition(
    name="Rainbow",  # Will be overridden by base color in state manager
    duration=0,
    speed=50,
    intensity=60,
    palette=[RGBColor(0, 0, 0)],
)

EFFECT_SPEAKING = EffectDefinition(
    name="Spectrum",  # Audio-reactive effect
    duration=0,
    speed=100,
    intensity=100,
    palette=[RGBColor(0, 0, 0)],
)

EFFECT_ERROR = EffectDefinition(
    name="Solid",
    duration=0,
    speed=100,
    intensity=100,
    palette=[RGBColor(255, 0, 0)],  # Red error
)

# Fallback: direct color (Solid effect with single color)
EFFECT_DIRECT = EffectDefinition(
    name="Solid",
    duration=0,
    speed=100,
    intensity=100,
    palette=[RGBColor(0, 0, 0)],
)


def get_effect_for_state(state: str) -> EffectDefinition:
    """Get the effect definition for a state name."""
    from .rgb_state_manager import JarvisRGBState

    mapping = {
        JarvisRGBState.IDLE.value: EFFECT_IDLE,
        JarvisRGBState.LISTENING.value: EFFECT_LISTENING,
        JarvisRGBState.THINKING.value: EFFECT_THINKING,
        JarvisRGBState.SPEAKING.value: EFFECT_SPEAKING,
        JarvisRGBState.ERROR.value: EFFECT_ERROR,
    }
    return mapping.get(state, EFFECT_DIRECT)