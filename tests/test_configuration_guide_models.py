"""Manual download commands follow the wizard's model recommendations."""

from pathlib import Path
import re

import pytest

from jarvis.config import DEFAULT_EMBEDDING_MODEL
from jarvis.utils.vram import get_recommended_model_pair


CONFIGURATION_GUIDE = Path(__file__).resolve().parents[1] / 'docs' / 'CONFIGURATION.md'

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(('heading', 'model_budget_mb'), [
    ('Standard setup', None),
    ('Low-memory setup', 0),
])
def test_manual_setup_pulls_the_recommended_models(heading, model_budget_mb):
    guide = CONFIGURATION_GUIDE.read_text(encoding='utf-8')
    _, section_heading, section = guide.partition(f'\n##### {heading}\n')
    assert section_heading, f'No separate commands for {heading.lower()}'
    commands = re.search(r'^\x60{3}[^\n]*\n(.*?)^\x60{3}$', section, re.MULTILINE | re.DOTALL)
    assert commands, f'No download commands for {heading.lower()}'

    downloads = []
    for line in commands[1].splitlines():
        pull = re.fullmatch(r'ollama pull (\S+)', line)
        assert pull, f'Unexpected command in {heading.lower()}: {line}'
        downloads.append(pull[1])

    chat, fast = get_recommended_model_pair(model_budget_mb)
    assert sorted(downloads) == sorted({chat, fast, DEFAULT_EMBEDDING_MODEL})
