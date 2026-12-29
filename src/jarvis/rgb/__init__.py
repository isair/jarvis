"""RGB module public interface.

Exposes the OpenRGB controller, state manager, audio visualizer, and
effect definitions. Used by the daemon and desktop app.
"""
from __future__ import annotations

from .openrgb_controller import (
    OpenRGBClient,
    OpenRGBConnectionError,
    OpenRGBError,
    RGBColor,
    RGBDevice,
    RGBEffect,
    RGBZone,
)
from .rgb_state_manager import (
    JarvisRGBState,
    RGBConfig,
    RGBEffectConfig,
    RGBStateManager,
)
from .audio_visualizer import RGBAudioVisualizer
from .rgb_effects import (
    EFFECT_ERROR,
    EFFECT_IDLE,
    EFFECT_LISTENING,
    EFFECT_SPEAKING,
    EFFECT_THINKING,
    EffectDefinition,
    get_effect_for_state,
)

__all__ = [
    "OpenRGBClient",
    "OpenRGBConnectionError",
    "OpenRGBError",
    "RGBColor",
    "RGBDevice",
    "RGBEffect",
    "RGBZone",
    "JarvisRGBState",
    "RGBConfig",
    "RGBEffectConfig",
    "RGBStateManager",
    "RGBAudioVisualizer",
    "EffectDefinition",
    "get_effect_for_state",
    "EFFECT_ERROR",
    "EFFECT_IDLE",
    "EFFECT_LISTENING",
    "EFFECT_SPEAKING",
    "EFFECT_THINKING",
]