"""Bounded, provider-agnostic rendering for shared reply delivery."""
import json
import re
import time

import pycountry

from ..debug import debug_log
from ..llm import CHAT_CONTEXT_TOKENS, get_llm_backend, resolve_model, Tier
from ..system_prompt import ENGLISH_SPEECH_RENDER_PROMPT, REPLY_RENDER_PROMPT, WRITTEN_LANGUAGE_PROMPT, REQUEST_LANGUAGE_PROMPT

_MAX_RENDER_INPUT_BYTES = 4096
_QUOTED_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"|“[^”]*”|«[^»]*»')
_QUOTED_OR_NUMERIC_LITERAL = re.compile(_QUOTED_LITERAL.pattern + r'|\b\d+(?:\.\d+)?\b')


def _prepare(text, protect_numbers=False):
    packet = {'text_to_translate': text}
    content = json.dumps(packet, ensure_ascii=False)
    if len(content.encode('utf-8')) > _MAX_RENDER_INPUT_BYTES:
        return None
    prefix = 'JARVIS_LITERAL_'
    while prefix in content:
        prefix = '_' + prefix
    literals = []
    def protect(match):
        marker = f'{prefix}{len(literals)}_END'
        literals.append((marker, match.group()))
        return marker
    masked = (_QUOTED_OR_NUMERIC_LITERAL if protect_numbers else _QUOTED_LITERAL).sub(protect, text)
    content = json.dumps({**packet, 'text_to_translate': masked}, ensure_ascii=False)
    if len(content.encode('utf-8')) > _MAX_RENDER_INPUT_BYTES:
        return None
    return content, literals, prefix


def _render(cfg, text, prompt, timeout, prepared):
    if prepared is None or timeout <= 0:
        debug_log('reply rendering: packet exceeds budget or deadline', 'planning')
        return text
    content, literals, prefix = prepared
    if literals:
        prompt += (f" Protected literal tokens beginning with {prefix} are already positioned "
                   "inside text_to_translate. Keep each token inline in its corresponding translated "
                   "sentence, exactly once and in the same order. Return the translated passage itself.")
    try:
        rendered = get_llm_backend(cfg).direct(
            resolve_model(cfg, Tier.CHAT), prompt, content, timeout_sec=timeout,
            thinking=False, num_ctx=CHAT_CONTEXT_TOKENS, temperature=0.0, max_tokens=2048,
        )
    except Exception as exc:
        debug_log(f'reply rendering unavailable: {type(exc).__name__}', 'planning')
        return text
    if not isinstance(rendered, str) or not rendered.strip():
        return text
    # Guard against prompt leakage: small models sometimes echo fragments of
    # the rendering instructions instead of the translated text.
    _leak_markers = (
        "text_to_translate",
        "without JSON",
        "without a preamble",
        "Return only the complete translated",
        "complete translated text",
    )
    if any(marker.lower() in rendered.lower() for marker in _leak_markers):
        debug_log("reply rendering: prompt leak detected, using original", "planning")
        return text
    markers = [marker for marker, _ in literals]
    positions = [rendered.find(marker) for marker in markers]
    if (any(rendered.count(marker) != 1 for marker in markers)
            or positions != sorted(positions) or rendered.count(prefix) != len(markers)):
        debug_log('reply rendering: literal preservation failed', 'planning')
        return text
    for marker, literal in literals:
        rendered = rendered.replace(marker, literal)
    debug_log('reply rendering: translated reply prepared', 'planning')
    return rendered.strip()


def _language_name(code):
    if not isinstance(code, str) or not re.fullmatch(r'[A-Za-z]{2,3}', code):
        return None
    code = code.lower()
    entry = (pycountry.languages.get(alpha_2=code) if len(code) == 2 else
             pycountry.languages.get(alpha_3=code) or pycountry.languages.get(bibliographic=code))
    return entry.name if entry is not None else None


def render_english_speech(cfg, text: str, protect_numbers=False, deadline=None) -> str:
    """Translate completed spoken output without execution authority."""
    timeout = float(cfg.llm_chat_timeout_sec) if deadline is None else deadline - time.monotonic()
    return _render(cfg, text, ENGLISH_SPEECH_RENDER_PROMPT, timeout, _prepare(text, protect_numbers))


_GERMAN_WORDS = frozenset({
    "der", "die", "das", "und", "ist", "nicht", "ein", "eine", "einen",
    "einem", "fuer", "für", "mit", "wir", "sie", "ich", "du", "haben",
    "kann", "bitte", "hallo", "danke", "guten", "morgen", "wie", "geht",
    "dir", "dein", "eure", "sich", "mir", "mich", "dich", "ich", "du",
    "sie", "wir", "alle", "kein", "keine", "erzähl", "erklär", "beschreib",
    "zeig", "mach", "hab", "hat", "sind", "war", "waren", "können",
    "müssen", "soll", "will", "oder", "aber", "wenn", "dass", "nach",
    "von", "zu", "im", "den", "dem", "des", "bei", "aus", "auf", "auch",
    "noch", "nun", "hier", "dort", "gut", "schon", "nur",
})
_ENGLISH_WORDS = frozenset({
    "the", "and", "is", "not", "a", "an", "for", "with", "we", "you", "i",
    "have", "can", "please", "hello", "hi", "thanks", "good", "morning",
    "how", "are", "my", "your", "this", "that", "it", "to", "of", "in",
    "on", "as", "was", "were", "be", "been", "would", "could", "should",
})
_SHORT_GERMAN_OPENERS = frozenset({
    "hallo", "hi", "hey", "guten", "danke", "bitte", "ja", "nein",
    "servus", "moin", "gruess", "grüß",
})
_SHORT_ENGLISH_OPENERS = frozenset({
    "hello", "hey", "hi", "thanks", "thank", "good", "morning", "yes", "no",
})


def _looks_german(text: str) -> bool:
    """Cheap heuristic to skip a redundant German translation call."""
    if not isinstance(text, str) or not text.strip():
        return False
    stripped = text.strip()
    if len(stripped) <= 32:
        first = re.split(r"\s+", stripped, maxsplit=1)[0].lower().strip("!.,?")
        if first in _SHORT_GERMAN_OPENERS:
            return True
        if first in _SHORT_ENGLISH_OPENERS:
            return False
    words = re.findall(r"[^\W\d_]+", stripped.lower())
    if not words:
        return False
    german = sum(word in _GERMAN_WORDS for word in words)
    english = sum(word in _ENGLISH_WORDS for word in words)
    # A single umlaut in another language (e.g. Turkish "Türkçe") is not
    # enough; require a German function word alongside diacritics, or a
    # clear German stopword majority. This prevents silent translation of
    # non-German requests that merely contain umlauts.
    if any(char in stripped for char in "äöüß") and german >= 1:
        return True
    if german >= 2:
        return True
    return german > english and german >= 1


def looks_german(text: str) -> bool:
    """Public language heuristic used before silent translations."""
    return _looks_german(text)


def render_german_speech(cfg, text: str, protect_numbers=False, deadline=None) -> str:
    """Translate completed spoken output into German."""
    if _looks_german(text):
        debug_log('reply rendering: already German, skipping translation', 'planning')
        return text
    timeout = float(cfg.llm_chat_timeout_sec) if deadline is None else deadline - time.monotonic()
    prompt = REPLY_RENDER_PROMPT.format(language="German")
    return _render(cfg, text, prompt, timeout, _prepare(text, protect_numbers))


def render_written_reply(cfg, request: str, text: str, cancel_event=None, protect_numbers=False, deadline=None) -> str:
    """Select the request's written language, then translate the completed text."""
    return _render_request_text(cfg, request, text, WRITTEN_LANGUAGE_PROMPT, None, cancel_event, protect_numbers, deadline)


def render_timer_announcement(cfg, request: str, text: str, language=None, cancel_event=None, deadline=None) -> str:
    """Translate future expiry speech into the captured or inferred request language."""
    return _render_request_text(cfg, request, text, REQUEST_LANGUAGE_PROMPT, language, cancel_event, True, deadline)


def _render_request_text(cfg, request, text, language_prompt, known_language, cancel_event, protect_numbers, deadline):
    prepared = _prepare(text, protect_numbers)
    fallback = text
    if deadline is None:
        deadline = time.monotonic() + float(cfg.llm_chat_timeout_sec)
    if cancel_event is not None and cancel_event.is_set():
        return fallback
    if known_language is not None:
        target = _language_name(known_language)
        if target is None:
            return fallback
        return _render(cfg, fallback, REPLY_RENDER_PROMPT.format(language=target),
                       deadline - time.monotonic(), prepared)
    reference = json.dumps({'current_request': request}, ensure_ascii=False)
    if prepared is None or len(reference.encode('utf-8')) > _MAX_RENDER_INPUT_BYTES:
        debug_log('written rendering: packet exceeds budget', 'planning')
        return fallback
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return fallback
    try:
        language = get_llm_backend(cfg).direct(
            resolve_model(cfg, Tier.CHAT), language_prompt, reference,
            timeout_sec=remaining, thinking=False,
            num_ctx=CHAT_CONTEXT_TOKENS, temperature=0.0, max_tokens=8,
        )
    except Exception as exc:
        debug_log(f'written language unavailable: {type(exc).__name__}', 'planning')
        return fallback
    if cancel_event is not None and cancel_event.is_set():
        return fallback
    if not isinstance(language, str):
        return fallback
    language = _language_name(language.strip())
    if language is None:
        debug_log('written language: invalid classification', 'planning')
        return fallback
    debug_log('written language selected for translation', 'planning')
    return _render(cfg, fallback, REPLY_RENDER_PROMPT.format(language=language),
                   deadline - time.monotonic(), prepared)
