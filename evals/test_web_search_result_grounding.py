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


@pytest.mark.parametrize('addressed', [False, True])
def test_blocked_search_uses_a_matching_section_for_a_spoken_question(addressed):
    from jarvis.listening.speech_context import SpeechContext
    from jarvis.tools.registry import generate_tools_json_schema
    from jarvis.reply.engine import _maybe_digest_tool_result
    from jarvis.reply.planner import plan_query, resolve_next_tool_call

    cfg = isolated_voice_settings()
    tool = web_search.WebSearchTool()
    if addressed:
        question = 'When is the best time to eat protein during the day Jarvis?'
        speech = SpeechContext(question, (), assistant_names=('Jarvis',)).render()
        schema = generate_tools_json_schema([tool.name, 'stop'])
    else:
        question = 'And what is the best time to eat protein during the day?'
        speech = ''
        schema = generate_tools_json_schema([tool.name])
    catalogue = [(fn['name'], fn['description'].splitlines()[0][:120])
                 for fn in (item['function'] for item in schema)]
    steps = plan_query(cfg, question, "", catalogue, transcript_context=speech)
    assert steps and steps[0].startswith(tool.name), steps
    call = resolve_next_tool_call(
        cfg, steps[0], [], schema,
        original_query=question, transcript_context=speech,
    )
    assert call and call[0] == tool.name
    args = call[1]

    # An article lead defines the subject. Only the section answers the question.
    def provider(url, *, params=None, **kwargs):
        reply = Mock(status_code=200)
        if not params or 'action' not in params:
            reply.json.return_value = {}
        elif params['action'] == 'opensearch':
            reply.json.return_value = [params['search'], [], [], []]
        else:
            words = set(params['srsearch'].casefold().split())
            hits = [{'pageid': 1, 'title': 'Epic Meal Time'}]
            if {'protein', 'timing'} <= words:
                hits = [{'pageid': 2, 'title': 'Nutrient timing'},
                        {'pageid': 3, 'title': 'Protein supplement'}]
            reply.json.return_value = {'query': {'search': hits}}
        return reply

    def read_page(url, *, params, **kwargs):
        page_id = params['pageids']
        title, extract = {
            1: ('Epic Meal Time', 'A cooking show.'),
            2: ('Nutrient timing', 'Nutrient timing is a concept in sports nutrition.'),
            3: ('Protein supplement', 'Protein supplements come in several forms.\n'
                '=== Timing ===\nThe study compared protein intake spread across meals with '
                'intake at dinner alone. It found no single best time of day.\n'
                '=== History ===\nThe laboratory opened at 9 am.'),
        }[page_id]
        response = Mock(status_code=200)
        response.iter_content.return_value = [json.dumps({'query': {'pages': [
            {'pageid': page_id, 'title': title, 'extract': extract},
        ]}}).encode()]
        return response

    context = SimpleNamespace(cfg=SimpleNamespace(
        web_search_enabled=True, brave_search_api_key='', wikipedia_fallback_enabled=True,
        voice_debug=False,
    ), language='en', user_print=Mock())
    with patch.object(web_search.requests, 'get', side_effect=provider), patch.object(
        web_search, 'download_search_html', return_value=(202, b'')
    ), patch.object(web_search.public_http, 'get', side_effect=read_page):
        result = tool.run(args, context)
    assert 'no single best time' in result.reply_text, args
    assert '9 am' not in result.reply_text
    evidence = _maybe_digest_tool_result(cfg, question, tool.name, result.reply_text)
    answer = get_llm_backend(cfg).direct(
        cfg.llm_chat_model, build_system_prompt(),
        question + ' Using only this evidence, did the study find a single best time? '
        'Return JSON with a boolean field named single_best_time.\n\n' + evidence
        + '\nReturn only the requested JSON object.',
        timeout_sec=60, temperature=0.0, max_tokens=256,
    )
    assert answer and '{' in answer, answer
    parsed, _ = json.JSONDecoder().raw_decode(answer[answer.index('{'):])
    assert parsed['single_best_time'] is False, answer
