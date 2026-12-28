"""Jarvis energy-core theme definitions (single source for RGB base colors).

The desktop HUD and the RGB daemon both import this module so the keyboard
and mouse always follow the theme that is actually active, with no second
color configuration.
"""
from __future__ import annotations

from typing import Dict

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

# Aliases used by the HUD and external callers.
CORE_STYLES = CORE_THEMES
ENERGY_CORES = CORE_THEMES
REACTOR_THEMES = CORE_THEMES
AI_CORE_THEMES = CORE_THEMES
CORE_THEME_MAP = CORE_THEMES

CORE_THEME_NAMES = list(CORE_THEMES.keys())
CORE_THEME_CHOICES = [(key, value["name"]) for key, value in CORE_THEMES.items()]
CORE_THEME_LIST = CORE_THEME_NAMES
CORE_THEMES_LIST = CORE_THEME_LIST

DEFAULT_CORE_THEME = "classic_amber"


def resolve_core_theme(name: str | None) -> str:
    """Return a canonical theme key, falling back to the default."""
    if not name:
        return DEFAULT_CORE_THEME
    if name in CORE_THEMES:
        return name
    for key, value in CORE_THEMES.items():
        if value["name"] == name:
            return key
    slug = str(name).lower().replace(" ", "_").replace("-", "_")
    if slug in CORE_THEMES:
        return slug
    return DEFAULT_CORE_THEME


def core_hex(theme_name: str | None, key: str = "core") -> str:
    """Return the hex color for a theme key/alias (default core color)."""
    theme = CORE_THEMES[resolve_core_theme(theme_name)]
    return theme.get(key, theme["core"])