"""Offline checks on the final written answer, independent of the actor."""

import re

from langid import classify


def language_result(answer, words, expected_language):
    """Allow bare required names and codes, but classify any accompanying prose."""
    answer = answer or ""
    tokens = set(re.findall(r"\w+", answer.casefold()))
    labels = set(re.findall(r"\w+", " ".join(words).casefold()))
    if not tokens:
        language = "unknown"
    elif tokens <= labels:
        language = "neutral"
    else:
        language, _ = classify(answer)
    return {
        "expected_language": expected_language,
        "response_language": language,
        "language_ok": language in {expected_language, "neutral"},
    }
