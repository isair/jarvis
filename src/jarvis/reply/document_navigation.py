"""Foreground-only literal navigation. Document contents never enter model context."""

import re
import sys
from dataclasses import dataclass

from ..debug import debug_log

CHAT_SWITCH_SECONDS = 3
MAX_UNITS = 250_000
UNVERIFIED = "I couldn't verify the highlight. Check the selection in TextEdit."


@dataclass(frozen=True)
class View:
    identity: object
    text: str
    span: tuple[int, int]
    visible: tuple[int, int]


def request(cfg, text, source):
    """An explicit configured prefix reserves the request even if the target is invalid."""
    phrase = getattr(cfg, "textedit_find_phrase", "")
    if (
        source not in ("voice", "chat")
        or not isinstance(phrase, str)
        or not phrase.strip()
    ):
        return None
    body = text.strip()
    if source == "voice":
        names = [cfg.wake_word, *cfg.wake_aliases]
        for name in sorted(filter(None, names), key=len, reverse=True):
            match = re.match(re.escape(name) + r"[\s,，:：]+", body, re.IGNORECASE)
            if match:
                body = body[match.end() :]
                break
    prefix = re.match(
        re.escape(phrase.strip()) + r"(?:[\s,，:：]+|$)", body, re.IGNORECASE
    )
    if not prefix:
        return None
    term = body[prefix.end() :].strip()
    if source == "voice":
        term = term.removesuffix(".").removesuffix("。").rstrip()
    if len(term) >= 2 and (term[0], term[-1]) in (
        ('"', '"'),
        ("“", "”"),
        ("«", "»"),
        ("「", "」"),
    ):
        term = term[1:-1]
    return term


def units(text):
    return len(text.encode("utf-16-le")) // 2


def highlight(page, term, stopped):
    if not term.strip() or len(term) > 256 or not term.isprintable():
        return "Give me a single short passage to find in TextEdit."
    before = page.read()
    if before.span[1]:
        return "Clear the existing selection in TextEdit first."
    pattern = re.compile(re.escape(term), re.IGNORECASE)
    found = pattern.search(before.text)
    if not found:
        return "I couldn't find that text in the document."
    if pattern.search(before.text, found.start() + 1):
        return "There are multiple matches. Give me a longer passage."
    span = (units(before.text[: found.start()]), units(found.group()))
    if stopped() or page.read() != before or stopped():
        return "The document or session changed. I stopped before selecting."
    page.select(span, stopped)
    after = page.read()
    start, length = after.visible
    if (
        stopped()
        or after.identity != before.identity
        or after.text != before.text
        or after.span != span
        or start > span[0]
        or start + length < sum(span)
    ):
        return UNVERIFIED
    debug_log("Verified a visible TextEdit selection", "desktop")
    return "I highlighted the text in TextEdit."


def navigate(term, source, cancelled, stopped):
    if not term:
        return "Give me the text to find in TextEdit."
    if source == "chat" and cancelled.wait(CHAT_SWITCH_SECONDS):
        return None
    if stopped():
        return None
    try:
        page = open_textedit()
    except Exception as exc:  # noqa: BLE001 - native bridge failures must stop routing
        debug_log(f"TextEdit unavailable ({type(exc).__name__})", "desktop")
        return (
            "I need one saved .txt document focused in TextEdit on macOS "
            "and Accessibility permission."
        )
    try:
        return highlight(page, term, stopped)
    except Exception as exc:  # noqa: BLE001 - never retry an uncertain selection
        debug_log(f"TextEdit navigation stopped ({type(exc).__name__})", "desktop")
        return UNVERIFIED


def open_textedit():
    if sys.platform != "darwin":
        raise OSError
    from .textedit_ax import TextEdit

    return TextEdit()
