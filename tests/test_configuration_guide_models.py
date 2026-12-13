"""Documented model names exist in the catalogue.

A model name is a word that starts with a catalogue family and carries a size,
such as `gemma4:e4b` or `gemma-4-12b`, plus the name on an `ollama pull` line.
Names are read from Markdown prose, code fences and Python comments, so a stale
example fails even when it sits in a comment instead of a document. Tests use
models outside the catalogue on purpose, so they are not scanned.
"""

from pathlib import Path
import re

import pytest

from jarvis.config import (
    SUPPORTED_CHAT_MODELS,
    SUPPORTED_EMBEDDING_MODEL_IDS,
    SUPPORTED_FAST_MODEL_IDS,
)

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = [
    ROOT / 'README.md',
    *(ROOT / 'docs').rglob('*.md'),
    *(ROOT / 'src').rglob('*.spec.md'),
    *(ROOT / 'src').rglob('*.py'),
]
SUPPORTED = {*SUPPORTED_CHAT_MODELS, *SUPPORTED_FAST_MODEL_IDS, *SUPPORTED_EMBEDDING_MODEL_IDS}
PULL = re.compile(r'^\s*ollama\s+pull\s+(\S+)', re.IGNORECASE)
WORD = re.compile(r'[A-Za-z][A-Za-z0-9._:-]*')


def _leading_letters(name: str) -> str:
    """The letters a model name starts with, so `gemma4:e4b` gives `gemma`."""
    match = re.match(r'[a-z]+', name)
    return match.group() if match else ''


FAMILIES = '|'.join(sorted({_leading_letters(name) for name in SUPPORTED} - {''}))
# Lower case only, so provider ids such as `gemma-4-E4B-it` do not count.
MODEL_NAME = re.compile(rf'^(?:{FAMILIES})[a-z0-9._:-]*\d+(?:\.\d+)?b')

pytestmark = pytest.mark.unit


def _documented_names(document: Path):
    """Yield (where, name) for every model name the document mentions."""
    for number, line in enumerate(document.read_text(encoding='utf-8').splitlines(), start=1):
        where = f'{document.relative_to(ROOT).as_posix()}:{number}'
        pull = PULL.match(line)
        if pull:
            yield where, pull.group(1)
            continue
        for word in WORD.findall(line):
            name = word.rstrip('.,;:')
            if MODEL_NAME.match(name):
                yield where, name


def test_documented_model_names_are_in_the_catalogue():
    documented = [(where, name) for document in DOCUMENTS for where, name in _documented_names(document)]
    assert documented, 'The docs must name the models they tell readers to use'
    stale = [f'{where} {name}' for where, name in documented if name not in SUPPORTED]
    assert not stale, 'These names are not catalogue models:\n' + '\n'.join(stale)
