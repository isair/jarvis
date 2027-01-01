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
        # In field lists, currency symbols, item codes and punctuation can
        # outweigh the language of the labels. Keep words from values too.
        sample = answer
        if answer.count(":") >= 2:
            words_only = [word for word in re.findall(r"\w+", answer) if word.isalpha()]
            if words_only:
                sample = " ".join(words_only)
        language, _ = classify(sample)
    return {
        "expected_language": expected_language,
        "response_language": language,
        "language_ok": language in {expected_language, "neutral"},
    }
