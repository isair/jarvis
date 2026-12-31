"""Daemon generations own their countdown services and teardown ordering."""
from threading import Event, Lock
from types import SimpleNamespace

import pytest
from jarvis import daemon
from jarvis.tools.builtin import timer

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures('no_network')]


@pytest.fixture
def isolated_daemon(monkeypatch, mock_config, tmp_path):
    from jarvis.tools import registry

    monkeypatch.setattr(registry, '_mcp_tools_cache', {})
    monkeypatch.setattr(registry, '_mcp_config_cache', {})
    mock_config.mcps = {}
    mock_config.db_path = str(tmp_path / 'owned.db')
    mock_config.location_enabled = False
    mock_config.dictation_enabled = False
    monkeypatch.delenv("JARVIS_STDIN_IPC", raising=False)
    for name in ('_global_db', '_global_cfg', '_global_dialogue_memory', '_global_task_manager',
                 '_global_tts_engine', '_global_dictation_engine', '_global_voice_listener',
                 '_warm_profile_graph_listener', '_chat_cancel_event'):
        monkeypatch.setattr(daemon, name, None)
    monkeypatch.setattr(daemon, '_global_stop_requested', False)
    monkeypatch.setattr(timer, '_manager_instance', None)
    monkeypatch.setattr(timer, '_alarm_registry_instance', timer.AlarmRegistry())
    monkeypatch.setattr(timer, '_emit_alarm_event', lambda *args: None)
    monkeypatch.setattr(timer.AlarmRegistry, '_stdout_is_tty', staticmethod(lambda: False))
    monkeypatch.setattr(daemon, '_chat_query_lock', Lock())
    monkeypatch.setattr(daemon, 'load_settings', lambda: mock_config)
    monkeypatch.setattr(daemon, '_install_signal_handlers', lambda: None)
    monkeypatch.setattr(daemon, '_check_and_update_diary', lambda *args, **kwargs: None)
    monkeypatch.setattr('jarvis.tools.external.mcp_runtime.shutdown_runtime', lambda: None)


@pytest.mark.parametrize('smoke', [False, True])
def test_daemon_drains_timers_before_tts_and_reopens_for_its_next_run(monkeypatch, isolated_daemon, smoke):
    managers, entries = [], []

    def start_countdown():
        manager = timer.get_timer_manager()
        manager.set_announcer(lambda entry, on_terminal: None)
        managers.append(manager)
        entries.append(manager.start(30, 'Owned daemon countdown'))
        daemon.request_stop()

    def stop_tts():
        assert not entries[-1].timer.is_alive(), 'TTS retired before its countdown worker'
        with pytest.raises(RuntimeError, match='shut down'):
            managers[-1].start(1, 'After shutdown')

    def listener(*args, **kwargs):
        # Smoke mode constructs services without starting capture.
        if smoke:
            start_countdown()
        return SimpleNamespace(
            start=lambda: pytest.fail("Unexpected smoke capture") if smoke else start_countdown(),
            stop=lambda: None, join=lambda **kw: None, is_alive=lambda: False,
        )

    monkeypatch.setattr(daemon, 'VoiceListener', listener)
    monkeypatch.setattr(daemon, 'create_tts_engine', lambda **kw: SimpleNamespace(enabled=False, stop=stop_tts))
    try:
        daemon._run_daemon(smoke_test=smoke)
        daemon._run_daemon(smoke_test=smoke)
        assert len(managers) == 2 and managers[0] is not managers[1]
    finally:
        for manager in managers:
            manager.cancel_all()
        for entry in entries:
            entry.timer.join(2)


def test_failed_start_drains_task_and_countdown_before_speech(monkeypatch, mock_config, isolated_daemon):
    mock_config.background_tasks_enabled = True
    entered, cancelled, speaking = Event(), Event(), Event()
    entries = []
    stopped_early = Event()

    def reply(db, *args, cancel_event, **kwargs):
        manager = timer.get_timer_manager()
        manager.set_announcer(lambda entry, on_terminal: None)
        entries.append(manager.start(60, 'Owned countdown'))
        entered.set()
        if cancel_event.wait(5) and db.conn.execute('SELECT 1').fetchone()[0] == 1:
            cancelled.set()
        return ''

    def fail_listener(*args, **kwargs):
        assert speaking.is_set()
        daemon.submit_task('Start a countdown')
        assert entered.wait(3)
        raise RuntimeError('Listener unavailable')

    def stop_speech():
        if not cancelled.is_set() or any(entry.timer.is_alive() for entry in entries):
            stopped_early.set()
        speaking.clear()

    monkeypatch.setattr('jarvis.reply.engine.run_reply_engine', reply)
    monkeypatch.setattr(daemon, 'VoiceListener', fail_listener)
    monkeypatch.setattr(daemon, 'create_tts_engine', lambda **kwargs: SimpleNamespace(
        enabled=True, start=speaking.set, stop=stop_speech))
    try:
        with pytest.raises(RuntimeError, match='Listener unavailable'):
            daemon._run_daemon()
        assert cancelled.is_set(), 'Task failed to drain with a usable database'
        assert not any(entry.timer.is_alive() for entry in entries), 'Countdown survived failed startup'
        assert not speaking.is_set(), 'Speech engine survived failed startup'
        assert not stopped_early.is_set()
        with pytest.raises(RuntimeError, match='shut down'):
            timer.get_timer_manager().start(60, 'After failed startup')
        with pytest.raises(RuntimeError):
            daemon.submit_task('After failed startup')

        def restart():
            entries.append(timer.get_timer_manager().start(60, 'New session'))
            daemon.request_stop()

        monkeypatch.setattr(daemon, 'VoiceListener', lambda *a, **kw: SimpleNamespace(
            start=restart, stop=lambda: None, join=lambda **kw: None, is_alive=lambda: False))
        daemon._run_daemon()
        assert not entries[-1].timer.is_alive()
        assert not speaking.is_set()
        assert not stopped_early.is_set()
    finally:
        timer.get_timer_manager().shutdown(timeout_sec=2)


@pytest.mark.parametrize('dictation_fails', [False, True])
def test_failed_ipc_start_releases_capture_without_requesting_a_diary(
    monkeypatch, mock_config, isolated_daemon, dictation_fails,
):
    listener, speech, diary, hotkey = Event(), Event(), Event(), Event()
    mock_config.dictation_enabled = True

    def start_dictation():
        hotkey.set()
        if dictation_fails:
            raise RuntimeError('Hotkey unavailable')

    def unavailable():
        assert listener.is_set() and speech.is_set()
        assert hotkey.is_set() is not dictation_fails
        raise RuntimeError('IPC unavailable')

    monkeypatch.setenv('JARVIS_STDIN_IPC', '1')
    monkeypatch.delattr(daemon.sys, 'frozen', raising=False)
    monkeypatch.setattr(daemon, 'threading', SimpleNamespace(
        Thread=lambda **kw: SimpleNamespace(start=unavailable)))
    monkeypatch.setattr(daemon, 'VoiceListener', lambda *a, **kw: SimpleNamespace(
        start=listener.set, stop=listener.clear, join=lambda **kw: None, transcribe_lock=Lock()))
    monkeypatch.setattr('jarvis.dictation.dictation_engine.DictationEngine', lambda **kw: SimpleNamespace(
        start=start_dictation, stop=hotkey.clear, _started=True))
    monkeypatch.setattr(daemon, 'create_tts_engine', lambda **kwargs: SimpleNamespace(
        enabled=True, start=speech.set, stop=speech.clear))
    monkeypatch.setattr(daemon, '_check_and_update_diary', lambda *a, **kw: diary.set())
    with pytest.raises(RuntimeError, match='IPC unavailable'):
        daemon._run_daemon()
    assert not hotkey.is_set()
    assert not listener.is_set()
    assert not speech.is_set()
    assert not diary.is_set()
