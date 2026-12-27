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


def qt_key_to_canonical(key, text: str | None = None) -> str:
    """Map a Qt key event to the canonical form.

    ``text`` is QKeyEvent.text(); using it preserves shifted characters and
    punctuation that do not have dedicated Qt enum names.
    """
    from PyQt6.QtCore import Qt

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
