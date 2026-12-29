"""Canonical key names shared by Qt key events and pynput listeners.

Canonical forms:
  - character keys: ``char:a``, ``char:A``, ``char: ``
  - special keys:   ``Key.escape``, ``Key.f1``, ``Key.ctrl``, ...
Modifier side variants (ctrl_r/ctrl_l) collapse to ``ctrl`` because the
runtime fallback and several backends cannot distinguish them reliably.
"""

from __future__ import annotations


def normalize_key_name(name: str) -> str:
    raw = str(name)
    lower = raw.lower()
    if lower.startswith(("ctrl", "control")):
        return "ctrl"
    if lower.startswith("alt"):
        return "alt"
    if lower.startswith("shift"):
        return "shift"
    if lower.startswith("meta") or lower.startswith("gui"):
        return "meta"
    return raw


def pynput_key_to_canonical(key) -> str:
    name = getattr(key, "name", None)
    char = getattr(key, "char", None)
    if name is not None and char is None:
        return f"Key.{normalize_key_name(name)}"
    if char is not None:
        return f"char:{char}"
    return str(key)


def qt_key_value_to_canonical(value: int) -> str:
    """Map a Qt key value to the canonical form used by the PTT controller."""
    from PyQt6.QtCore import Qt

    mapping = {
        int(Qt.Key.Key_Control): "Key.ctrl",
        int(Qt.Key.Key_Shift): "Key.shift",
        int(Qt.Key.Key_Alt): "Key.alt",
        int(Qt.Key.Key_Meta): "Key.meta",
        int(Qt.Key.Key_Escape): "Key.escape",
        int(Qt.Key.Key_Space): "char: ",
        int(Qt.Key.Key_Return): "char:\r",
        int(Qt.Key.Key_Enter): "char:\r",
        int(Qt.Key.Key_Tab): "char:\t",
        int(Qt.Key.Key_Backspace): "char:\b",
    }
    for offset, char in enumerate("abcdefghijklmnopqrstuvwxyz"):
        mapping[int(Qt.Key.Key_A) + offset] = f"char:{char}"
    for offset, digit in enumerate("0123456789"):
        mapping[int(Qt.Key.Key_0) + offset] = f"char:{digit}"
    for offset in range(1, 25):
        mapping[int(Qt.Key.Key_F1) + offset - 1] = f"Key.f{offset}"
    return mapping.get(int(value), f"Key.{int(value)}")


_VALID_SPECIAL_KEYS = {
    "ctrl", "alt", "shift", "meta", "escape", "caps_lock", "num_lock",
    "print", "scroll_lock", "pause", "insert", "home", "end", "page_up",
    "page_down", "left", "right", "up", "down",
}


def is_valid_canonical_key(key: str) -> bool:
    """Return True for a canonical key that can be registered globally.

    Numeric Qt key values (for example "Key.16781571") are rejected. They are
    not stable user-facing key names and QKeySequence can misinterpret them,
    which previously registered a garbage global key instead of the requested
    one. The settings UI and the global hotkey path both use this check.
    """
    text = str(key)
    if text.startswith("char:"):
        return len(text) > 5 and len(text[5:]) == 1
    if text.startswith("Key."):
        name = text[4:]
        if name.isdigit():
            return False
        if name.startswith("f") and name[1:].isdigit():
            return 1 <= int(name[1:]) <= 24
        return name in _VALID_SPECIAL_KEYS
    return False


def invalid_key_reason(key: str) -> str:
    return (f"Invalid PTT key {str(key)!r}. Use a key name such as 'Key.f9' "
            "or 'char:a' in Settings, then restart Jarvis.")


def normalize_configured_key(key: str) -> str:
    """Normalize configured key names, including old numeric Qt key values.

    Numeric values from older Qt-based captures are mapped when they match a
    known Qt key.  Unknown numeric values are preserved rather than guessed,
    so the focused fallback can still handle them if the toolkit reports them.
    """
    text = str(key).strip()
    if text.startswith("char:"):
        return text
    if text.startswith("Key."):
        name = text[4:]
        if name.isdigit():
            return qt_key_value_to_canonical(int(name))
        return f"Key.{normalize_key_name(name)}"
    if text.startswith("Key_"):
        name = text[4:]
        if name.isdigit():
            return qt_key_value_to_canonical(int(name))
        return f"Key.{normalize_key_name(name)}"
    return text


def qt_key_to_canonical(key, text: str | None = None) -> str:
    """Map a Qt key event to the canonical form.

    ``text`` is QKeyEvent.text(); using it preserves shifted characters and
    punctuation that do not have dedicated Qt enum names.
    """
    from PyQt6.QtCore import Qt

    if isinstance(key, int) and not isinstance(key, Qt.Key):
        return qt_key_value_to_canonical(key)

    if text and len(text) == 1 and text.isprintable():
        # Do not treat modifier-only events as characters.
        if key not in (
            Qt.Key.Key_Shift, Qt.Key.Key_Control, Qt.Key.Key_Alt,
            Qt.Key.Key_Meta,
        ):
            return f"char:{text}"

    mapping = {
        Qt.Key.Key_Space: "char: ",
        Qt.Key.Key_Return: "char:\r",
        Qt.Key.Key_Enter: "char:\r",
        Qt.Key.Key_Tab: "char:\t",
        Qt.Key.Key_Backspace: "char:\b",
        Qt.Key.Key_Escape: "Key.escape",
        Qt.Key.Key_Control: "Key.ctrl",
        Qt.Key.Key_Alt: "Key.alt",
        Qt.Key.Key_Shift: "Key.shift",
        Qt.Key.Key_Meta: "Key.meta",
        Qt.Key.Key_CapsLock: "Key.caps_lock",
        Qt.Key.Key_NumLock: "Key.num_lock",
        Qt.Key.Key_Print: "Key.print",
        Qt.Key.Key_ScrollLock: "Key.scroll_lock",
        Qt.Key.Key_Pause: "Key.pause",
        Qt.Key.Key_Insert: "Key.insert",
        Qt.Key.Key_Home: "Key.home",
        Qt.Key.Key_End: "Key.end",
        Qt.Key.Key_PageUp: "Key.page_up",
        Qt.Key.Key_PageDown: "Key.page_down",
        Qt.Key.Key_Left: "Key.left",
        Qt.Key.Key_Right: "Key.right",
        Qt.Key.Key_Up: "Key.up",
        Qt.Key.Key_Down: "Key.down",
    }
    if key in mapping:
        return mapping[key]
    if Qt.Key.Key_F1 <= key <= Qt.Key.Key_F24:
        return f"Key.f{int(key) - int(Qt.Key.Key_F1) + 1}"
    if Qt.Key.Key_A <= key <= Qt.Key.Key_Z:
        # No usable text (e.g. synthetic event): use lowercase letter.
        return f"char:{chr(ord('a') + (int(key) - int(Qt.Key.Key_A)))}"
    if Qt.Key.Key_0 <= key <= Qt.Key.Key_9:
        return f"char:{int(key) - int(Qt.Key.Key_0)}"
    return f"Key.{int(key)}"


def format_key(canonical: str) -> str:
    if canonical.startswith("char:"):
        char = canonical[5:]
        if char == " ":
            return "Space"
        if char in ("\r", "\n"):
            return "Enter"
        if char == "\t":
            return "Tab"
        if char == "\b":
            return "Backspace"
        return f"'{char}'"
    if canonical.startswith("Key."):
        name = canonical[4:].replace("_", " ")
        specials = {
            "ctrl": "Ctrl", "alt": "Alt", "shift": "Shift", "meta": "Meta",
            "escape": "Escape", "space": "Space", "enter": "Enter",
            "tab": "Tab", "backspace": "Backspace",
        }
        if name in specials:
            return specials[name]
        if name.startswith("f") and name[1:].isdigit():
            return name.upper()
        return name.title()
    return canonical.replace("_", " ").title()
