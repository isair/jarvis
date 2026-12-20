"""Local chat grounds answers in real search results rather than navigation."""
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from evals.conftest import requires_judge_llm
from evals.helpers import isolated_voice_settings, voice_config
from jarvis.llm import get_llm_backend
from jarvis.system_prompt import build_system_prompt
from jarvis.tools.builtin import web_search

pytestmark = [pytest.mark.eval, requires_judge_llm]


@pytest.mark.parametrize('title', ['展覧会', 'فن', 'Privacy festival'])
def test_short_search_titles_ground_answers_in_article_not_navigation(title):
    html = ('<meta charset="utf-8">'
            '<a href="https://navigation.test/about">About the festival website</a>'
            f'<a class="result-link" href="https://source.test/article">{title}</a>').encode()
    instant = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {})
    cfg = SimpleNamespace(web_search_enabled=True, voice_debug=False,
                          brave_search_api_key='', wikipedia_fallback_enabled=False)

    def fetch(urls, **kwargs):
        return ('The Kestrel festival takes place in Bristol.'
                if urls[0][1] == 'https://source.test/article'
                else 'The website editor works in London.')

    with patch.object(web_search.requests, 'get', return_value=instant), patch.object(
            web_search, 'download_search_html', return_value=(200, html)), patch.object(
            web_search, '_cascade_fetch', side_effect=fetch):
        result = web_search.WebSearchTool().run(
            {'search_query': 'Which city hosts the Kestrel festival?'},
            SimpleNamespace(cfg=cfg, language=None, user_print=Mock()),
        )
    assert result.success, result.reply_text
    assert 'https://source.test/article' in result.reply_text
    assert 'navigation.test' not in result.reply_text
    cfg = voice_config()
    answer = get_llm_backend(cfg).direct(
        cfg.llm_chat_model, build_system_prompt(),
        'Using only the search result below, which city hosts the Kestrel festival? '
        'Return only a JSON object with a city field.\n\n'+result.reply_text,
        timeout_sec=60, temperature=0.0, max_tokens=256,
    )
    assert answer, 'No reply'
    start = answer.find('{')
    assert start >= 0, answer
    parsed, _ = json.JSONDecoder().raw_decode(answer[start:])
    assert parsed == {'city': 'Bristol'}, answer


@pytest.mark.parametrize('use_default_digest', [False, True])
def test_long_question_after_block_uses_only_evidence_in_the_article(use_default_digest):
    from jarvis.reply.engine import _maybe_digest_tool_result

    question = 'Which city hosts the Kestrel festival and how much do tickets cost?'
    instant = Mock(status_code=200)
    instant.json.return_value = {}
    prefix = Mock(status_code=200)
    prefix.json.return_value = [question, [], [], []]
    full_text = Mock(status_code=200)
    full_text.json.return_value = {'query': {'search': []}}
    article = Mock(status_code=200)
    article.iter_content.return_value = [json.dumps({'query': {'pages': [
        {'index': 1, 'title': 'Kestrel festival', 'extract': 'The Kestrel festival takes place in Bristol.'},
    ]}}).encode()]
    cfg = SimpleNamespace(web_search_enabled=True, voice_debug=False,
                          brave_search_api_key='', wikipedia_fallback_enabled=True)
    with patch.object(web_search.requests, 'get', side_effect=[instant, prefix, full_text]), patch.object(
        web_search, 'download_search_html', return_value=(202, b'')
    ), patch.object(web_search.public_http, 'get', return_value=article):
        result = web_search.WebSearchTool().run(
            {'search_query': question}, SimpleNamespace(cfg=cfg, language='en', user_print=Mock()),
        )
    assert result.success
    assert 'https://en.wikipedia.org/wiki/Kestrel_festival' in result.reply_text
    fenced = result.reply_text.split('<<<BEGIN UNTRUSTED WEB EXTRACT>>>')[1].split('<<<END UNTRUSTED WEB EXTRACT>>>')[0]
    assert 'Bristol' in fenced
    cfg = isolated_voice_settings()
    evidence = result.reply_text
    if use_default_digest:
        evidence = _maybe_digest_tool_result(cfg, question, 'webSearch', evidence)
        assert 'Bristol' in evidence, evidence
    answer = get_llm_backend(cfg).direct(
        cfg.llm_chat_model, build_system_prompt(),
        question + ' Use only this result. Return only a JSON object with city and price fields, using null for missing facts.\n\n'
        + evidence + '\nReturn only the requested JSON object.', timeout_sec=60, temperature=0.0, max_tokens=256,
    )
    assert answer and '{' in answer, answer
    parsed, _ = json.JSONDecoder().raw_decode(answer[answer.index('{'):])
    assert parsed == {'city': 'Bristol', 'price': None}, answer
