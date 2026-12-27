"""
🎨 Jarvis UI Themes

Shared stylesheets for Qt interfaces, matching the Memory Viewer's
deep space theme with amber accents.
"""

from __future__ import annotations

import os
import tempfile

# Color palette
COLORS = {
    "bg_primary": "#0a0b0f",
    "bg_secondary": "#12141a",
    "bg_tertiary": "#1a1d26",
    "bg_card": "#161920",
    "bg_hover": "#1e222c",
    
    "accent_primary": "#f59e0b",
    "accent_secondary": "#fbbf24",
    "accent_glow": "rgba(245, 158, 11, 0.15)",
    "accent_muted": "#92400e",
    
    "text_primary": "#f4f4f5",
    "text_secondary": "#a1a1aa",
    "text_muted": "#71717a",
    
    "border": "#27272a",
    "border_glow": "rgba(245, 158, 11, 0.3)",
    
    "success": "#22c55e",
    "success_light": "#4ade80",
    "warning": "#f59e0b",
    "warning_light": "#fbbf24",
    "error": "#ef4444",
    "error_light": "#f87171",
}

THEME_PALETTES = {
    "dark_amber": {"bg_primary": "#0a0b0f", "bg_secondary": "#12141a", "bg_tertiary": "#1a1d26", "bg_card": "#161920", "bg_hover": "#1e222c", "accent_primary": "#f59e0b", "accent_secondary": "#fbbf24", "text_primary": "#f4f4f5", "text_secondary": "#a1a1aa", "text_muted": "#71717a", "border": "#27272a"},
    "dark_graphite": {"bg_primary": "#0d0e12", "bg_secondary": "#16181f", "bg_tertiary": "#1e2129", "bg_card": "#181b22", "bg_hover": "#22262f", "accent_primary": "#6b7280", "accent_secondary": "#9ca3af", "text_primary": "#e5e7eb", "text_secondary": "#9ca3af", "text_muted": "#6b7280", "border": "#2a2d35"},
    "dark_blue": {"bg_primary": "#0a0e1a", "bg_secondary": "#111827", "bg_tertiary": "#1a2235", "bg_card": "#141b2d", "bg_hover": "#1e293b", "accent_primary": "#3b82f6", "accent_secondary": "#60a5fa", "text_primary": "#f1f5f9", "text_secondary": "#94a3b8", "text_muted": "#64748b", "border": "#1e293b"},
    "light": {"bg_primary": "#f8fafc", "bg_secondary": "#f1f5f9", "bg_tertiary": "#e2e8f0", "bg_card": "#ffffff", "bg_hover": "#e8edf3", "accent_primary": "#d97706", "accent_secondary": "#f59e0b", "text_primary": "#0f172a", "text_secondary": "#475569", "text_muted": "#94a3b8", "border": "#cbd5e1"},
}

def _resolve_palette(theme, accent=None):
    p = dict(THEME_PALETTES.get(theme, THEME_PALETTES["dark_amber"]))
    if accent:
        p["accent_primary"] = accent
        p["accent_secondary"] = accent
    return p

def get_theme_stylesheet(theme: str = "dark_amber", accent: str | None = None) -> str:
    p = _resolve_palette(theme, accent)
    is_light = theme == "light"
    text_on_accent = "#0a0b0f"
    return f"""
    QWidget {{ background-color: {p['bg_primary']}; color: {p['text_primary']}; }}
    QMainWindow, QDialog, QWizard, QWizardPage {{ background-color: {p['bg_primary']}; }}
    QPushButton {{ background-color: {p['bg_secondary']}; color: {p['text_primary']}; border: 1px solid {p['border']}; border-radius: 8px; padding: 6px 14px; }}
    QPushButton:hover {{ background-color: {p['bg_hover']}; border-color: {p['accent_primary']}; }}
    QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background-color: {p['bg_secondary']}; color: {p['text_primary']}; border: 1px solid {p['border']}; border-radius: 6px; padding: 4px 8px; }}
    QLineEdit:focus, QTextEdit:focus {{ border-color: {p['accent_primary']}; }}
    QLabel {{ color: {p['text_primary']}; }}
    QGroupBox {{ border: 1px solid {p['border']}; border-radius: 8px; margin-top: 12px; padding-top: 8px; color: {p['text_secondary']}; font-weight: 600; }}
    QTabWidget::pane {{ border: 1px solid {p['border']}; border-radius: 8px; }}
    QTabBar::tab {{ background: {p['bg_secondary']}; color: {p['text_secondary']}; border: 1px solid {p['border']}; border-bottom: none; border-top-left-radius: 6px; border-top-right-radius: 6px; padding: 6px 14px; margin-right: 2px; }}
    QTabBar::tab:selected {{ background: {p['bg_secondary']}; color: {p['accent_secondary']}; }}
    QTabBar::tab:hover {{ background: {p['bg_hover']}; }}
    QScrollBar:vertical {{ background: transparent; width: 8px; }}
    QScrollBar::handle:vertical {{ background: {p['border']}; border-radius: 4px; min-height: 20px; }}
    QScrollBar::handle:vertical:hover {{ background: {p['accent_primary']}; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    QMenuBar {{ background: {p['bg_secondary']}; color: {p['text_primary']}; }}
    QMenuBar::item:selected {{ background: {p['bg_hover']}; }}
    QMenu {{ background: {p['bg_secondary']}; color: {p['text_primary']}; border: 1px solid {p['border']}; border-radius: 8px; padding: 4px; menu-scrollable: 1; }}
    QMenu::item {{ padding: 8px 24px; border-radius: 4px; }}
    QMenu::item:selected {{ background: {p['accent_primary']}; color: {text_on_accent}; }}
    QMenu::item:disabled {{ color: {p['text_muted']}; }}
    QToolTip {{ background: {p['bg_secondary']}; color: {p['text_primary']}; border: 1px solid {p['border']}; border-radius: 4px; padding: 4px; }}
    QProgressBar {{ background: {p['bg_secondary']}; border: 1px solid {p['border']}; border-radius: 4px; text-align: center; }}
    QProgressBar::chunk {{ background: {p['accent_primary']}; border-radius: 3px; }}
    """



CHAT_THEME_STYLESHEET = f"""
    QMainWindow#chatWindow, QWidget#phoneShell {{ background: transparent; }}
    QWidget#chatSurface {{
        background: {COLORS['bg_primary']}; border: 1px solid {COLORS['border']};
        border-radius: 28px;
    }}
    QWidget#chatSurface QWidget {{ background: transparent; }}
    QLabel#chatEyebrow {{ color: {COLORS['text_muted']}; font-size: 10px; letter-spacing: 2px; }}
    QLabel#chatName {{ color: {COLORS['text_primary']}; font-size: 24px; font-weight: 600; }}
    QLabel#chatCapsule {{
        color: {COLORS['accent_secondary']}; background: {COLORS['bg_secondary']};
        border: 1px solid {COLORS['border_glow']}; border-radius: 12px;
        padding: 5px 12px; font-size: 10px; letter-spacing: 2px;
    }}
    QPushButton#chatWindowControl {{
        color: {COLORS['text_secondary']}; background: transparent; border: none;
        border-radius: 18px; padding: 0; font-size: 19px; min-width: 36px;
    }}
    QPushButton#chatWindowControl:hover {{ background: {COLORS['bg_hover']}; color: {COLORS['text_primary']}; }}
    QPushButton#chatWindowControl:focus {{ border: 1px solid {COLORS['accent_primary']}; }}
    QLabel#chatEmptyTitle {{ font-size: 24px; font-weight: 600; color: {COLORS['text_primary']}; }}
    QLabel#chatEmptyDetail {{ font-size: 13px; color: {COLORS['text_secondary']}; }}
    QWidget#chatSurface QWidget#chatComposer {{ background: {COLORS['bg_secondary']}; border: 1px solid {COLORS['border']}; border-radius: 22px; }}
    QWidget#chatSurface QLabel#chatHomeIndicator {{ background: {COLORS['text_muted']}; border-radius: 2px; }}
    QScrollBar:vertical {{ background: transparent; width: 5px; margin: 0; }}
    QScrollBar::handle:vertical {{ background: {COLORS['border']}; border-radius: 2px; min-height: 28px; }}
"""


# Comprehensive Qt stylesheet matching the Memory Viewer's design
JARVIS_THEME_STYLESHEET = """
    QWidget#download_card {
        background-color: #161920;
        border: 1px solid #27272a;
        border-radius: 12px;
    }
    QMainWindow, QDialog, QWizard, QWizardPage {
        background-color: #0a0b0f;
    }
    
    QWidget {
        background-color: #0a0b0f;
        color: #f4f4f5;
        font-family: '.AppleSystemUIFont', 'Segoe UI', sans-serif;
    }
    
    QLabel {
        color: #f4f4f5;
        background: transparent;
    }
    
    QLabel#title {
        font-size: 18px;
        font-weight: 600;
        color: #f4f4f5;
    }
    
    QLabel#subtitle {
        font-size: 12px;
        color: #71717a;
    }
    
    QLabel#section_title {
        font-size: 16px;
        font-weight: bold;
        color: #fbbf24;
    }
    
    QTextEdit, QPlainTextEdit {
        background-color: #12141a;
        color: #f4f4f5;
        border: 1px solid #27272a;
        border-radius: 10px;
        padding: 12px;
        selection-background-color: rgba(245, 158, 11, 0.3);
        selection-color: #fbbf24;
    }
    
    QTextEdit:focus, QPlainTextEdit:focus {
        border-color: #f59e0b;
    }
    
    QLineEdit {
        background-color: #12141a;
        color: #f4f4f5;
        border: 1px solid #27272a;
        border-radius: 8px;
        padding: 8px 12px;
        selection-background-color: rgba(245, 158, 11, 0.3);
    }
    
    QLineEdit:focus {
        border-color: #f59e0b;
    }
    
    QLineEdit::placeholder {
        color: #71717a;
    }
    
    QPushButton {
        background-color: #1a1d26;
        color: #f4f4f5;
        border: 1px solid #27272a;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 500;
    }
    
    QPushButton:hover {
        background-color: #1e222c;
        border-color: #f59e0b;
        color: #fbbf24;
    }
    
    QPushButton:pressed {
        background-color: rgba(245, 158, 11, 0.15);
    }
    
    QPushButton:disabled {
        background-color: #12141a;
        color: #71717a;
        border-color: #1a1d26;
    }
    
    QPushButton#primary {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
            stop:0 #f59e0b, stop:1 #d97706);
        color: #0a0b0f;
        border: none;
        font-weight: 600;
    }
    
    QPushButton#primary:hover {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
            stop:0 #fbbf24, stop:1 #f59e0b);
    }
    
    QPushButton#primary:disabled {
        background: #27272a;
        color: #71717a;
    }
    
    QPushButton#danger {
        background-color: #1a1d26;
        border-color: #ef4444;
        color: #ef4444;
    }
    
    QPushButton#danger:hover {
        background-color: rgba(239, 68, 68, 0.15);
        border-color: #f87171;
        color: #f87171;
    }
    
    QComboBox {
        background-color: #12141a;
        color: #f4f4f5;
        border: 1px solid #27272a;
        border-radius: 8px;
        padding: 8px 12px;
        min-width: 120px;
    }
    
    QComboBox:hover {
        border-color: #f59e0b;
    }
    
    QComboBox::drop-down {
        border: none;
        width: 24px;
    }
    
    QComboBox::down-arrow {
        image: none;
        border-left: 5px solid transparent;
        border-right: 5px solid transparent;
        border-top: 6px solid #71717a;
        margin-right: 8px;
    }
    
    QComboBox QAbstractItemView {
        background-color: #161920;
        color: #f4f4f5;
        border: 1px solid #27272a;
        border-radius: 8px;
        selection-background-color: rgba(245, 158, 11, 0.15);
        selection-color: #fbbf24;
    }
    
    QCheckBox {
        color: #f4f4f5;
        spacing: 8px;
        background: transparent;
    }
    
    QCheckBox::indicator {
        width: 18px;
        height: 18px;
        border: 1px solid #27272a;
        border-radius: 4px;
        background-color: transparent;
    }
    
    QCheckBox::indicator:hover {
        border-color: #f59e0b;
    }
    
    QCheckBox::indicator:checked {
        background-color: #f59e0b;
        border-color: #f59e0b;
    }
    
    QRadioButton {
        color: #f4f4f5;
        spacing: 8px;
        background: transparent;
    }
    
    QRadioButton::indicator {
        width: 18px;
        height: 18px;
        border: 1px solid #27272a;
        border-radius: 9px;
        background-color: #12141a;
    }
    
    QRadioButton::indicator:hover {
        border-color: #f59e0b;
    }
    
    QRadioButton::indicator:checked {
        background-color: #f59e0b;
        border-color: #f59e0b;
    }
    
    QProgressBar {
        background-color: #12141a;
        border: 1px solid #27272a;
        border-radius: 6px;
        height: 8px;
        text-align: center;
    }
    
    QProgressBar::chunk {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
            stop:0 #f59e0b, stop:1 #fbbf24);
        border-radius: 5px;
    }
    
    QScrollArea {
        background: transparent;
        border: none;
    }
    
    QScrollBar:vertical {
        background-color: #12141a;
        width: 10px;
        border-radius: 5px;
        margin: 0;
    }
    
    QScrollBar::handle:vertical {
        background-color: #27272a;
        border-radius: 5px;
        min-height: 30px;
    }
    
    QScrollBar::handle:vertical:hover {
        background-color: #f59e0b;
    }
    
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
        height: 0;
    }
    
    QScrollBar:horizontal {
        background-color: #12141a;
        height: 10px;
        border-radius: 5px;
    }
    
    QScrollBar::handle:horizontal {
        background-color: #27272a;
        border-radius: 5px;
        min-width: 30px;
    }
    
    QScrollBar::handle:horizontal:hover {
        background-color: #f59e0b;
    }
    
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
        width: 0;
    }
    
    QGroupBox {
        background-color: #161920;
        border: 1px solid #27272a;
        border-radius: 12px;
        margin-top: 12px;
        padding: 16px;
        padding-top: 24px;
        font-weight: 500;
    }
    
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 16px;
        padding: 0 8px;
        color: #a1a1aa;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    QTabWidget::pane {
        background-color: #161920;
        border: 1px solid #27272a;
        border-radius: 12px;
        top: -1px;
    }
    
    QTabBar::tab {
        background-color: #12141a;
        color: #a1a1aa;
        border: 1px solid #27272a;
        border-bottom: none;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        padding: 10px 20px;
        margin-right: 2px;
    }
    
    QTabBar::tab:selected {
        background-color: #161920;
        color: #fbbf24;
        border-color: #27272a;
        border-bottom-color: #161920;
    }
    
    QTabBar::tab:hover:!selected {
        background-color: #1a1d26;
        color: #f4f4f5;
    }
    
    QSpinBox, QDoubleSpinBox {
        background-color: #12141a;
        color: #f4f4f5;
        border: 1px solid #27272a;
        border-radius: 8px;
        padding: 8px 12px;
    }
    
    QSpinBox:focus, QDoubleSpinBox:focus {
        border-color: #f59e0b;
    }
    
    QSpinBox::up-button, QDoubleSpinBox::up-button,
    QSpinBox::down-button, QDoubleSpinBox::down-button {
        background-color: #1a1d26;
        border: none;
        width: 20px;
    }

    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
        background-color: #f59e0b;
    }

    
    QListWidget {
        background-color: #12141a;
        color: #f4f4f5;
        border: 1px solid #27272a;
        border-radius: 10px;
        padding: 8px;
    }
    
    QListWidget::item {
        padding: 8px 12px;
        border-radius: 6px;
    }
    
    QListWidget::item:selected {
        background-color: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
    }
    
    QListWidget::item:hover:!selected {
        background-color: #1e222c;
    }
    
    QMessageBox {
        background-color: #0a0b0f;
    }
    
    QMessageBox QLabel {
        color: #f4f4f5;
    }
    
    QToolTip {
        background-color: #161920;
        color: #f4f4f5;
        border: 1px solid #27272a;
        border-radius: 6px;
        padding: 6px 10px;
    }
    
    QMenu {
        menu-scrollable: 1;
        background-color: #161920;
        color: #f4f4f5;
        border: 1px solid #27272a;
        border-radius: 8px;
        padding: 4px;
    }
    
    QMenu::item {
        padding: 8px 24px;
        border-radius: 4px;
    }
    
    QMenu::item:selected {
        background-color: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
    }
    
    QMenu::item:disabled {
        color: #71717a;
    }

    QMenu::separator {
        height: 1px;
        background-color: #27272a;
        margin: 4px 8px;
    }
    
    /* Wizard-specific styles */
    QWizard QPushButton {
        min-width: 100px;
    }
    
    QWizard QLabel#qt_watermark_label {
        background: transparent;
    }
    
    /* Card-style container */
    QFrame#card {
        background-color: #161920;
        border: 1px solid #27272a;
        border-radius: 12px;
        padding: 16px;
    }
"""


WIZARD_STYLESHEET = f"""
    QWizard {{ background: {COLORS['bg_primary']}; }}
    QWizard QFrame#card {{
        background: {COLORS['bg_secondary']};
        border: 1px solid {COLORS['border']}; border-radius: 14px; padding: 0;
    }}
    QWizard QLabel#title {{
        color: {COLORS['text_primary']}; font-size: 28px; font-weight: 700;
    }}
    QWizard QLabel#subtitle {{
        color: {COLORS['text_secondary']}; font-size: 14px;
    }}
    QWizard QLabel#setupBrand {{
        color: {COLORS['accent_primary']}; font-size: 11px; font-weight: 700;
    }}
    QWizard QFrame#card[selected="true"] {{
        border-color: {COLORS['accent_primary']};
        background: {COLORS['bg_tertiary']};
    }}
    QWizard QLabel#setupStage {{
        color: {COLORS['text_muted']}; font-size: 11px; padding: 6px 10px;
        border-bottom: 2px solid {COLORS['border']};
    }}
    QWizard QLabel#setupStage[active="true"] {{
        color: {COLORS['text_primary']}; border-color: {COLORS['accent_primary']};
    }}
    QWizard QLabel#section_title {{
        color: {COLORS['text_primary']}; font-size: 15px; font-weight: 600;
    }}
    QWizard QPushButton {{ padding: 9px 16px; min-width: 80px; }}
    QWizard QPushButton#setupNext {{
        background: {COLORS['accent_primary']}; color: {COLORS['bg_primary']};
        border: none; font-weight: 600;
    }}
    QWizard QPushButton#setupNext:disabled {{
        background: {COLORS['bg_tertiary']}; color: {COLORS['text_muted']};
    }}
    QWizard QComboBox QLineEdit {{ padding: 0; border: none; background: transparent; }}
    QWizard QScrollArea {{ border: none; background: transparent; }}
"""


_CHECKMARK_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 18 18">'
    '<path d="M4 9l3.5 3.5L14 5" stroke="#0a0b0f" stroke-width="2.5" '
    'stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>'
)

_RADIO_DOT_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 18 18">'
    '<circle cx="9" cy="9" r="4" fill="#0a0b0f"/></svg>'
)

_ARROW_UP_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 12 12">'
    '<path d="M2.5 7.5L6 4l3.5 3.5" stroke="#a1a1aa" stroke-width="1.5" '
    'stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>'
)

_ARROW_DOWN_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 12 12">'
    '<path d="M2.5 4.5L6 8l3.5-3.5" stroke="#a1a1aa" stroke-width="1.5" '
    'stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>'
)

# Cached icon paths (created once per process)
_icon_dir: str | None = None


_ICON_STYLESHEET_TEMPLATE = """
    QCheckBox::indicator:checked {{
        image: url({check});
    }}
    QRadioButton::indicator:checked {{
        image: url({radio});
    }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
        image: url({arrow_up});
        width: 10px;
        height: 10px;
    }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: url({arrow_down});
        width: 10px;
        height: 10px;
    }}
"""


def _ensure_icons() -> dict[str, str]:
    """Write indicator SVGs to a temp directory, return {name: path} mapping."""
    global _icon_dir
    if _icon_dir is None:
        _icon_dir = tempfile.mkdtemp(prefix="jarvis_theme_")

    icons = {
        "check": _CHECKMARK_SVG,
        "radio": _RADIO_DOT_SVG,
        "arrow_up": _ARROW_UP_SVG,
        "arrow_down": _ARROW_DOWN_SVG,
    }
    paths: dict[str, str] = {}
    for name, svg in icons.items():
        path = os.path.join(_icon_dir, f"{name}.svg")
        if not os.path.exists(path):
            with open(path, "w") as f:
                f.write(svg)
        paths[name] = path.replace("\\", "/")
    return paths


def apply_theme(widget, theme: str = "dark_amber", accent: str | None = None) -> None:
    """Apply the Jarvis theme to a Qt widget, including SVG-based indicator icons."""
    icons = _ensure_icons()
    icon_css = _ICON_STYLESHEET_TEMPLATE.format(**icons)
    try:
        stylesheet = get_theme_stylesheet(theme, accent)
    except Exception:
        stylesheet = JARVIS_THEME_STYLESHEET
    widget.setStyleSheet(stylesheet + icon_css)


from PyQt6.QtCore import QObject, pyqtSignal


class ThemeManager(QObject):
    theme_changed = pyqtSignal(str, object)
    core_theme_changed = pyqtSignal(str)

    _instance = None

    def __init__(self, theme: str = "dark_amber", accent: str | None = None,
                 core_theme: str | None = None):
        super().__init__()
        self._theme = theme
        self._accent = accent
        self._core_theme = core_theme

    @classmethod
    def instance(cls, theme: str = "dark_amber", accent: str | None = None,
                 core_theme: str | None = None):
        if cls._instance is None:
            cls._instance = cls(theme, accent, core_theme)
        return cls._instance

    @classmethod
    def reset(cls):
        cls._instance = None

    @property
    def theme(self) -> str:
        return self._theme

    @property
    def accent(self) -> str | None:
        return self._accent

    @property
    def core_theme(self) -> str | None:
        return self._core_theme

    def set_theme(self, theme: str, accent: str | None = None) -> None:
        if theme not in THEME_PALETTES:
            theme = "dark_amber"
        changed = (theme != self._theme) or (accent != self._accent)
        self._theme = theme
        self._accent = accent
        if changed:
            self.theme_changed.emit(theme, accent)

    def set_core_theme(self, core_theme: str | None) -> None:
        if core_theme is None:
            return
        changed = (core_theme != self._core_theme)
        self._core_theme = core_theme
        if changed:
            self.core_theme_changed.emit(core_theme)

    def stylesheet(self) -> str:
        return get_theme_stylesheet(self._theme, self._accent)


# Re-export energy core themes for convenience / settings.
try:
    from desktop_app.ai_core_widget import (
        CORE_THEMES, CORE_STYLES, ENERGY_CORES, REACTOR_THEMES, AI_CORE_THEMES,
        CORE_THEME_NAMES, CORE_THEME_CHOICES, CORE_THEME_LIST, DEFAULT_CORE_THEME,
    )
except Exception:
    CORE_THEMES = {}
    CORE_STYLES = {}
    ENERGY_CORES = {}
    REACTOR_THEMES = {}
    AI_CORE_THEMES = {}
    CORE_THEME_NAMES = []
    CORE_THEME_CHOICES = []
    CORE_THEME_LIST = []
    DEFAULT_CORE_THEME = "classic_amber"
