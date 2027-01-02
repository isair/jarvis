"""Only an explicit foreground request may read controls from Localdive."""
import json
from dataclasses import replace
from threading import Event

import pytest

from jarvis.config import load_settings
from jarvis.llm import OllamaBackend
from jarvis.reply.engine import run_reply_engine
from jarvis.tools.external.mcp_client import MCPClient

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_network")]


@pytest.fixture
def settings(tmp_path, monkeypatch):
    path = tmp_path / 'config.json'
    monkeypatch.setenv('JARVIS_CONFIG_PATH', str(path))
    assert not load_settings().localdive_path
    command = tmp_path / 'Localdive folder' / 'localdive'
    path.write_text(json.dumps({'localdive_path': str(command),
                                'wake_word': 'Jarvis', 'wake_aliases': ['Nova']}))
    return load_settings()


def control(name, role='button', **state):
    return {'name': name, 'role': role, 'value': 'private-value', 'id': 'private-id',
            'box': [1, 2, 3, 4], 'state': {'visible': True, 'enabled': True, **state}}


@pytest.fixture
def io(monkeypatch):
    reads, prompts = [], []
    payload = {'ok': True, 'window': 'private-title', 'note': 'private-note', 'source': 'ax',
               'controls': [control('Save', enabled=False), control('Sync', 'switch', checked=True),
                            control('private-hidden', visible=False), control('private-input', 'textbox'),
                            control('private-prose', 'text'), control('user@example.org')]}
    def invoke(client, server_name, tool_name, arguments):
        reads.append((client.server_configs[server_name], tool_name, arguments))
        return {'text': json.dumps(payload), 'isError': False}

    def classify(self, model, messages, **kwargs):
        assert len(messages) == 2 and 'private-' not in str(messages)
        return {'message': {'content': '{"route":"inspect"}'}}

    def answer(self, model, system_prompt, user_content, **kwargs):
        prompts.append((system_prompt, user_content))
        return 'Reload is available.' if 'Reload' in user_content else 'Save is disabled.'

    monkeypatch.setattr(MCPClient, 'invoke_tool', invoke)
    monkeypatch.setattr(OllamaBackend, 'chat', classify)
    monkeypatch.setattr(OllamaBackend, 'direct', answer)
    return reads, prompts, payload


def ask(cfg, text, source='voice', cancel=None):
    return run_reply_engine(None, cfg, None, text, None, quiet=True, desktop_source=source,
                            cancel_event=cancel)


def test_voice_reads_only_visible_controls_in_a_tool_free_answer(settings, io):
    reads, prompts, payload = io
    reply = ask(settings, 'Nova, is the Save button available here?')
    assert reply == 'Save is disabled.'
    (server, name, args), = reads
    assert (server['command'], server['args'], name, args) == (settings.localdive_path, ['mcp'], 'controls', {})
    (system, data), = prompts
    assert 'Save' in data and 'Sync' in data and 'false' in data and 'checked' in data
    assert 'private-' not in data and 'user@example.org' not in data
    assert 'untrusted' in system.lower()
    payload['controls'] = []
    assert 'controls' in ask(settings, 'Jarvis, what changed?').lower()
    assert len(prompts) == 1


@pytest.mark.parametrize('provider,url', [('ollama', 'https://remote.example'),
                                         ('openai_compatible', 'http://127.0.0.1@remote.example/v1')])
def test_rejects_remote_backends_before_reading(settings, io, provider, url):
    cfg = replace(settings, llm_provider=provider, llm_base_url=url, ollama_base_url=url)
    from jarvis.reply.desktop_awareness import try_desktop_reply
    assert try_desktop_reply(cfg, 'What options are there?', 'voice') is None
    assert not io[0] and not io[1]


def test_chat_has_time_to_switch_windows_and_can_cancel(settings, io):
    cancelled = Event()
    def switch(seconds):
        assert seconds > 0
        cancelled.set()
        return True
    cancelled.wait = switch
    assert ask(settings, 'where is Save?', 'chat', cancelled) is None
    assert cancelled.is_set() and not io[0] and not io[1]
    ready = Event()
    ready.wait = lambda seconds: False
    assert ask(settings, 'where is Save?', 'chat', ready) == 'Save is disabled.'


@pytest.mark.parametrize('decision', ['{"route":"reported"}',
                                      '{"route":"other"}', 'inspect',
                                      '{"route":"inspect","click":true}',
                                      '{"route":true}', '{}', 'null', ''])
def test_only_an_exact_model_decision_allows_observation(settings, io, monkeypatch, decision):
    from jarvis.reply.desktop_awareness import try_desktop_reply

    monkeypatch.setattr(OllamaBackend, 'chat', lambda *a, **kw: {'message': {'content': decision}})
    assert try_desktop_reply(settings, 'What is the weather?', 'voice') is None
    assert not io[0] and not io[1]


@pytest.mark.parametrize('response', [
    {'message': {'content': '{"route":"other","route":"inspect"}'}},
    {'message': {'content': '{"route":"inspect","route":"inspect"}'}},
    {'message': {'content': '{"route":"inspect"}'}, 'done': False},
    {'message': {'content': '{"route":"inspect"}'}, 'done_reason': 'length'},
    {'choices': [{'message': {'content': '{"route":"inspect"}'}, 'finish_reason': 'length'}]},
])
def test_ambiguous_or_incomplete_decision_never_reads_the_window(settings, io, monkeypatch, response):
    from jarvis.reply.desktop_awareness import try_desktop_reply
    monkeypatch.setattr(OllamaBackend, 'chat', lambda *a, **kw: response)
    assert try_desktop_reply(settings, 'What is the weather?', 'voice') is None
    assert not io[0] and not io[1]


def test_an_action_is_refused_without_observation(settings, io, monkeypatch):
    monkeypatch.setattr(OllamaBackend, 'chat', lambda *a, **kw: {'message': {'content': '{"route":"operate_ui"}'}})
    assert 'cannot' in ask(settings, 'Please click Save for me.')
    assert not io[0] and not io[1]


def test_background_and_cancelled_calls_never_classify_or_observe(settings, io, monkeypatch):
    from jarvis.reply.desktop_awareness import try_desktop_reply
    monkeypatch.setattr(OllamaBackend, 'chat', lambda *a, **kw: pytest.fail('unexpected inference'))
    assert try_desktop_reply(settings, 'What is visible?', None) is None
    cancelled = Event()
    cancelled.set()
    assert try_desktop_reply(settings, 'What is visible?', 'chat', cancelled) is None
    assert not io[0]


@pytest.mark.parametrize('path', ['', 'localdive', 'relative/command'])
def test_missing_or_relative_command_never_opens_the_desktop(settings, io, path):
    from jarvis.reply.desktop_awareness import try_desktop_reply
    assert try_desktop_reply(replace(settings, localdive_path=path), 'Help', 'chat') is None
    assert not io[0] and not io[1]


def test_failure_does_not_offer_a_screenshot_or_echo_an_error(settings, io, monkeypatch):
    def unavailable(*a, **kw):
        raise OSError('private-error')
    monkeypatch.setattr(MCPClient, 'invoke_tool', unavailable)
    result = ask(settings, 'Jarvis, can I save?')
    assert 'Localdive' in result and 'private' not in result
    assert not io[1]


@pytest.mark.parametrize('response', [
    {'isError': True, 'text': 'private-error'},
    {'text': 'private-malformed'},
    {'text': '{"ok":false, "controls": [], "error":"private-error"}'},
    {'text': '{"ok":true,"controls":[{"name":"private-no-visibility","role":"button"}]}'},
])
def test_rejects_bad_payloads_without_disclosing_diagnostics(settings, io, monkeypatch, response):
    monkeypatch.setattr(MCPClient, 'invoke_tool', lambda *args, **kwargs: response)
    reply = ask(settings, 'Jarvis, tell me the options')
    assert 'private' not in reply and not io[1]


def test_sends_a_bounded_snapshot_and_masks_contacts(settings, io):
    io[2]['controls'] = [control('Print user@example.com')] + [
        control('🧑' * 100 + str(n)) for n in range(500)
    ]
    ask(settings, 'Jarvis, is Print available?')
    data = io[1][0][1]
    assert 'user@example.com' not in data and 'Print' in data
    assert len(data.encode()) < 8192
    assert json.loads(data)['partial'] is True


def test_model_transport_cannot_redirect_window_data(settings, io, monkeypatch):
    import requests
    seen = []
    class Redirect:
        status_code = 307
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
    def request(session, method, url, **kwargs):
        seen.append((session.trust_env, kwargs.get('allow_redirects', True)))
        return Redirect()
    monkeypatch.setattr(requests.Session, 'request', request)
    cfg = replace(settings, llm_provider='openai_compatible', llm_base_url='http://127.0.0.1:8000/v1')
    from jarvis.reply.desktop_awareness import try_desktop_reply
    assert try_desktop_reply(cfg, 'Is Print available?', 'voice') is None
    assert seen == [(False, False)]


def test_structured_mcp_result_ignores_extra_text(settings, io, monkeypatch):
    from types import SimpleNamespace
    from jarvis.tools.external.mcp_client import _result_to_dict

    response = SimpleNamespace(structuredContent=io[2], content=[], isError=False)
    monkeypatch.setattr(MCPClient, 'invoke_tool', lambda *a, **k: _result_to_dict(response))
    assert ask(settings, 'Jarvis, is Save available?') == 'Save is disabled.'


def test_rejects_an_oversized_response(settings, io, monkeypatch):
    payload = dict(io[2], note='x' * 1_100_000)
    monkeypatch.setattr(MCPClient, 'invoke_tool', lambda *a, **k: {'text': json.dumps(payload)})
    assert 'Localdive' in ask(settings, 'Jarvis, help')
    assert not io[1]


@pytest.mark.parametrize('url', ['http://username@localhost:11434', 'file://localhost/tmp', 'http://localhost:bad'])
def test_malformed_local_model_endpoints_do_not_authorise_reads(settings, io, url):
    from jarvis.reply.desktop_awareness import try_desktop_reply
    assert try_desktop_reply(replace(settings, ollama_base_url=url), 'What can I do?', 'voice') is None
    assert not io[0]


def test_dismissal_after_capture_stops_before_inference(settings, io, monkeypatch):
    cancelled = Event()
    def changed(*args, **kwargs):
        cancelled.set()
        return {'structuredContent': io[2]}
    monkeypatch.setattr(MCPClient, 'invoke_tool', changed)
    assert ask(settings, 'Jarvis, what can I do?', cancel=cancelled) is None
    assert not io[1]


def test_settings_enable_and_disable_the_selected_executable(qapp, tmp_path, monkeypatch):
    from desktop_app import settings_window as ui

    config = tmp_path / 'selected.json'
    config.write_text('{"_config_version":3,"unknown":true}')
    monkeypatch.setenv('JARVIS_CONFIG_PATH', str(config))
    monkeypatch.setattr(ui, 'get_input_devices', lambda: [('', 'Default')])
    monkeypatch.setattr(ui.QMessageBox, 'information', lambda *args: None)
    window = ui.SettingsWindow()
    try:
        assert window._config_path.resolve() == config.resolve()
        command = str(tmp_path / 'localdive')
        window._widgets['localdive_path'].setText(command)
        window._on_save()
        cfg = load_settings()
        assert cfg.localdive_path == command
        assert json.loads(config.read_text())['unknown'] is True
        window._widgets['localdive_path'].clear()
        assert window._config_path.resolve() == config.resolve()
        window._on_save()
        assert 'localdive_path' not in json.loads(config.read_text())
    finally:
        window.close()


def test_interactive_chat_and_voice_read_fresh_state_without_retaining_labels(settings, io, monkeypatch):
    from threading import Lock
    from types import SimpleNamespace
    from jarvis import daemon
    from jarvis.listening import listener
    from jarvis.memory.conversation import DialogueMemory

    history = DialogueMemory(inactivity_timeout=300, max_interactions=20)
    history.add_message('user', 'Earlier conversation')
    original = history.get_recent_messages()
    monkeypatch.setattr(daemon, '_global_dialogue_memory', history)
    monkeypatch.setattr(daemon, '_global_cfg', settings)
    monkeypatch.setattr(daemon, '_global_db', object())
    monkeypatch.setattr(daemon, '_global_stop_requested', False)
    monkeypatch.setattr(daemon, '_chat_query_lock', Lock())
    monkeypatch.setattr(listener, 'create_intent_judge', lambda cfg: None)
    replies, spoken = [], []
    done = Event()
    def complete(reply):
        replies.append(reply)
        done.set()

    daemon.submit_text_query('Can I save?', on_complete=complete)
    assert done.wait(6)
    assert replies == ['Save is disabled.']
    assert not spoken
    io[2]['controls'] = [control('Reload')]
    speaker = SimpleNamespace(enabled=True, speak=lambda text, **kwargs: spoken.append(text),
                              set_playback_callbacks=lambda *args: None)
    voice = listener.VoiceListener(None, settings, speaker, history)
    voice._start_thinking_tune = lambda: None
    voice._stop_thinking_tune = lambda: None
    try:
        voice._dispatch_query('Jarvis, what is available?',
                              language='en', generation=voice._capture_generation)
    finally:
        voice.stop()
    assert spoken == ['Reload is available.']
    assert 'Reload' in io[1][-1][1] and 'Save' not in io[1][-1][1]
    assert history.get_recent_messages() == original


@pytest.mark.parametrize('role,flag', [
    ('tab', 'selected'), ('checkbox', 'checked'), ('radio', 'checked'),
    ('switch', 'checked'), ('combobox', 'expanded'),
])
def test_control_state_distinguishes_unknown_from_false(settings, io, role, flag):
    io[2]['controls'] = [
        control('First', role, focused=True),
        control('Second', role, **{flag: False}),
        control('Third', role, **{flag: True}),
        control('Fourth', role, **{flag: 'false'}),
    ]
    ask(settings, 'Jarvis, describe the controls in the front window')
    controls = json.loads(io[1][0][1])['controls']
    assert [c.get(flag) for c in controls] == ['unknown', False, True, 'unknown']
    assert controls[0]['focused'] is True


@pytest.mark.parametrize('route,role,flag', [
    ('inspect_tab_selection', 'tab', 'selected'),
    ('inspect_checked', 'switch', 'checked'),
    ('inspect_expanded', 'combobox', 'expanded'),
])
def test_missing_requested_state_cannot_be_guessed(settings, io, monkeypatch, route, role, flag):
    from jarvis.reply.desktop_awareness import try_desktop_reply

    decision = json.dumps({'route': route})
    monkeypatch.setattr(OllamaBackend, 'chat', lambda *a, **kw: {'message': {'content': decision}})
    io[2]['controls'] = [
        control('Example', role, focused=True),
        control('Unrelated button', 'button', **{flag: True}),
    ]
    reply = try_desktop_reply(settings, 'Jarvis, describe the current state', 'voice')
    assert reply and 'cannot tell' in reply
    assert not io[1]
    io[2]['controls'] = [control('Example', role, focused=True, **{flag: False})]
    try_desktop_reply(settings, 'Jarvis, describe the current state', 'voice')
    assert json.loads(io[1][0][1])['controls'][0][flag] is False


@pytest.mark.parametrize('when', ['classification', 'capture'])
def test_shutdown_stops_desktop_work(settings, io, monkeypatch, when):
    from threading import Lock
    from jarvis import daemon
    monkeypatch.setattr(daemon, '_global_cfg', settings)
    monkeypatch.setattr(daemon, '_global_db', object())
    monkeypatch.setattr(daemon, '_global_dialogue_memory', object())
    monkeypatch.setattr(daemon, '_global_stop_requested', False)
    monkeypatch.setattr(daemon, '_chat_query_lock', Lock())
    if when == 'classification':
        def classify(*a, **kw):
            daemon.request_stop()
            return {'message': {'content': '{"route":"inspect"}'}}
        monkeypatch.setattr(OllamaBackend, 'chat', classify)
    else:
        def capture(*a, **kw):
            daemon.request_stop()
            return {'structuredContent': io[2]}
        monkeypatch.setattr(MCPClient, 'invoke_tool', capture)
    done = Event()
    replies = []

    def complete(value):
        replies.append(value)
        done.set()

    daemon.submit_text_query('Is Save available?', on_complete=complete)
    assert done.wait(6)
    assert not io[0] and not io[1]
    assert replies == [None]


def test_pause_during_voice_classification_prevents_observation(settings, io, monkeypatch):
    from jarvis import daemon
    from jarvis.listening import listener
    from jarvis.memory.conversation import DialogueMemory
    monkeypatch.setattr(daemon, '_global_stop_requested', False)
    monkeypatch.setattr(listener, 'create_intent_judge', lambda cfg: None)
    voice = listener.VoiceListener(None, settings, None, DialogueMemory())
    voice._start_thinking_tune = lambda: None
    voice._stop_thinking_tune = lambda: None
    paused = Event()

    def classify(*a, **kw):
        voice.stop()
        paused.set()
        return {'message': {'content': '{"route":"inspect"}'}}

    monkeypatch.setattr(OllamaBackend, 'chat', classify)
    try:
        voice._dispatch_query('Jarvis, is Save available?', language='en', generation=voice._capture_generation)
        assert paused.is_set()
        assert not io[0] and not io[1]
    finally:
        voice.stop()


@pytest.mark.parametrize('ipc', [False, True])
def test_desktop_turn_does_not_shift_chat_rewind(settings, io, monkeypatch, qapp, ipc):
    from threading import Lock
    from PyQt6.QtWidgets import QPushButton
    from desktop_app.chat_window import ChatWindow
    from jarvis import daemon
    from jarvis.memory.conversation import DialogueMemory
    history = DialogueMemory()
    monkeypatch.setattr(daemon, '_global_cfg', settings)
    monkeypatch.setattr(daemon, '_global_db', object())
    monkeypatch.setattr(daemon, '_global_dialogue_memory', history)
    monkeypatch.setattr(daemon, '_global_stop_requested', False)
    monkeypatch.setattr(daemon, '_chat_query_lock', Lock())
    events = []
    monkeypatch.setattr(daemon, '_emit_chat_event', lambda kind, data: events.append(
        daemon.CHAT_IPC_PREFIX + json.dumps({'type': kind, 'data': data})))
    window = ChatWindow(submit_fn=(lambda text: daemon.submit_text_query(text, use_ipc=True)) if ipc else None)
    try:
        window.input_widget.setPlainText('Is Save available?')
        window._send()
        assert daemon.wait_for_chat_worker(timeout_sec=6)
        for line in events:
            assert window.process_ipc_line(line)
        qapp.processEvents()
        assert window._messages[-1]['text'] == 'Save is disabled.'
        assert not history.get_recent_messages()
        for text in ('first', 'second'):
            history.add_message('user', text)
            window._append_user(text)
        buttons = [b for b in window.transcript_widget.findChildren(QPushButton)
                   if b.objectName().startswith('rewind_')]
        assert [b.objectName() for b in buttons] == ['rewind_1', 'rewind_2']
        submitted = []
        window._submit_fn = submitted.append
        buttons[-1].click()
        assert submitted == ['second']
        assert [m['content'] for m in history.get_recent_messages()] == ['first']
    finally:
        window.close()


def test_attached_website_never_inspects_the_front_window(settings, io):
    from jarvis.reply.desktop_awareness import try_desktop_reply
    from jarvis.tools.builtin.browser import browser_session

    with browser_session(object(), approve=lambda *_: False):
        assert try_desktop_reply(settings, 'Which tab is selected?', 'voice') is None
    assert not io[0] and not io[1]
    assert try_desktop_reply(settings, 'Which tab is selected?', 'voice') is not None
