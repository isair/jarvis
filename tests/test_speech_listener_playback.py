"""Echo timing and follow-up ownership follow actual local speech playback."""
import pytest
from jarvis import activity
from jarvis.output import tts as speech
from jarvis.listening.listener import VoiceListener

pytestmark = pytest.mark.unit


@pytest.fixture(params=[speech.PiperTTS, speech.ChatterboxTTS], ids=['piper', 'chatterbox'])
def playback(request, make_speech_backend, mock_config, monkeypatch):
    engine = make_speech_backend(request.param)
    mock_config.tune_enabled = False
    mock_config.hot_window_enabled = True
    monkeypatch.setattr('jarvis.listening.listener.create_intent_judge', lambda cfg: None)
    listener = VoiceListener(None, mock_config, engine, None)
    yield listener, engine
    listener.stop()


def test_all_played_speech_uses_preprocessed_text_and_exact_audio_duration(playback):
    listener, engine = playback
    raw = '**A local announcement**'
    request = engine.speak(raw)
    assert listener.echo_detector._last_tts_text == ''
    assert listener.echo_detector._tts_start_time == 0
    engine._run()
    assert listener.echo_detector._last_tts_text == request.text.lower()
    assert listener.echo_detector._tts_exact_duration == 1.0
    assert listener.echo_detector._last_tts_finish_time >= listener.echo_detector._tts_start_time > 0
    assert not listener.state_manager.is_hot_window_active()


def test_cancelled_unplayed_speech_cannot_replace_echo_history(playback):
    listener, engine = playback
    engine.speak('first')
    cancelled = engine.speak('second')
    cancelled.cancel()
    engine._run()
    assert listener.echo_detector._last_tts_text == 'first'
    assert listener.echo_detector._tts_exact_duration == 1.0


@pytest.mark.parametrize('result', ['answer', 'error', 'empty', 'disabled', 'failed-synthesis'])
def test_voice_dispatch_retains_thinking_until_delivery_or_terminal_failure(playback, monkeypatch, result):
    listener, engine = playback
    listener.cfg.hot_window_enabled = False
    from jarvis.reply import engine as reply
    def respond(*args, **kwargs):
        if result == 'error':
            raise RuntimeError('Owned reply failure')
        return '' if result == 'empty' else 'first'
    monkeypatch.setattr(reply, 'run_reply_engine', respond)
    if result == 'disabled':
        engine.enabled = False
    if result == 'failed-synthesis':
        monkeypatch.setattr(engine, '_speak_once', lambda request: False)
    listener._dispatch_query('question', generation=listener._capture_generation, language=None)
    state = activity.get_jarvis_state()
    if result in {'empty', 'disabled'}:
        assert state.state is activity.JarvisState.IDLE
    else:
        assert state.state is activity.JarvisState.THINKING
        assert listener.echo_detector._last_tts_text == ''
        engine._run()
        assert state.state is activity.JarvisState.IDLE
        if result == 'failed-synthesis':
            assert listener.echo_detector._last_tts_text == ''
        else:
            assert listener.echo_detector._tts_start_time > 0
            assert listener.echo_detector._last_tts_finish_time >= listener.echo_detector._tts_start_time


def test_stale_playback_finish_cannot_end_a_newer_echo_window(playback):
    listener, _ = playback
    first, second = speech.SpeechRequest('first'), speech.SpeechRequest('second')
    listener.on_playback_started(first, 1.0)
    listener.on_playback_started(second, 2.0)
    listener.on_playback_finished(first, 'interrupted')
    assert listener.echo_detector._last_tts_text == 'second'
    assert listener.echo_detector._last_tts_finish_time == 0
    listener.on_playback_finished(second, 'completed')
    assert listener.echo_detector._last_tts_finish_time > 0


@pytest.mark.parametrize('outcome', ['completed', 'cancelled', 'failed', 'error'])
def test_only_successful_voice_reply_opens_follow_up(playback, monkeypatch, outcome):
    from threading import Timer
    from types import SimpleNamespace

    from jarvis.listening import state_manager
    from jarvis.reply import engine as reply

    listener, engine = playback
    window = listener.state_manager
    timers = []
    now = 100.0

    def defer_timer(delay, callback):
        timer = Timer(delay, callback)
        timer.start = lambda: timers.append(timer)
        return timer

    monkeypatch.setattr(state_manager, 'threading', SimpleNamespace(Timer=defer_timer))
    monkeypatch.setattr(state_manager, 'time', SimpleNamespace(time=lambda: now))

    playback_admission = []

    def observe_start(request, duration):
        listener.on_playback_started(request, duration)
        playback_admission.append(('start', window.was_speech_during_hot_window(0)))

    def observe_finish(request, outcome):
        playback_admission.append(('finish', window.was_speech_during_hot_window(0)))
        listener.on_playback_finished(request, outcome)

    engine.set_playback_callbacks(observe_start, observe_finish)

    def respond(*args, **kwargs):
        if outcome == 'error':
            raise RuntimeError('Owned reply failure')
        return 'first'
    monkeypatch.setattr(reply, 'run_reply_engine', respond)
    requests = []
    speak = engine.speak
    def submit(*args, **kwargs):
        request = speak(*args, **kwargs)
        requests.append(request)
        return request
    monkeypatch.setattr(engine, 'speak', submit)
    if outcome == 'failed':
        monkeypatch.setattr(engine, '_speak_once', lambda request: False)
    listener._dispatch_query('question', generation=listener._capture_generation, language=None)
    assert not window.was_speech_during_hot_window(0)
    if outcome == 'cancelled':
        requests[0].cancel()
    engine._run()
    state = activity.get_jarvis_state()
    assert all(not admitted for _, admitted in playback_admission), playback_admission
    assert not window.is_hot_window_active()
    assert state.state is activity.JarvisState.IDLE
    assert window.was_speech_during_hot_window(0) is (outcome == 'completed')

    if outcome == 'completed':
        assert playback_admission == [('start', False), ('finish', False)]
        activation, = timers
        timers.clear()
        assert activation.interval == pytest.approx(window.echo_tolerance)
        now += activation.interval
        activation.run()
        assert window.is_hot_window_active()
        assert state.state is activity.JarvisState.LISTENING

        expiry, = timers
        timers.clear()
        assert expiry.interval == pytest.approx(window.hot_window_seconds)
        now += expiry.interval
        expiry.run()
        assert not window.is_hot_window_active()
        assert state.state is activity.JarvisState.IDLE
    assert not timers


def test_rejected_acknowledgement_releases_presence_without_a_thinking_tune(playback):
    listener, _ = playback
    state = activity.get_jarvis_state()
    listener._set_face_state_listening()
    assert state.state is activity.JarvisState.LISTENING
    listener._stop_thinking_tune()
    assert state.state is activity.JarvisState.IDLE
    listener._set_face_state_listening()
    state.set_state(activity.JarvisState.DICTATING)
    listener._stop_thinking_tune()
    assert state.state is activity.JarvisState.DICTATING


@pytest.mark.parametrize('control,interrupts', [('configured', True), ('ambient', False), ('stale', False)])
def test_synthesis_remains_interruptible_without_claiming_playback(playback, monkeypatch, control, interrupts):
    import threading
    import time
    listener, engine = playback
    entered, release = threading.Event(), threading.Event()
    completed, outcomes = [], []
    if isinstance(engine, speech.PiperTTS):
        target, method = engine._voice, 'synthesize'
    else:
        target, method = engine._model, 'generate'
    original = getattr(target, method)
    def held(*args, **kwargs):
        entered.set()
        assert release.wait(5), 'Owned synthesis was not released'
        return original(*args, **kwargs)
    monkeypatch.setattr(target, method, held)
    engine.speak('first', completion_callback=lambda: completed.append(True), terminal_callback=outcomes.append)
    worker = threading.Thread(target=engine._run)
    worker.start()
    try:
        assert entered.wait(3)
        assert not engine.is_speaking()
        assert listener.echo_detector._tts_start_time == 0
        utterance = 'unrelated ambient chatter' if control == 'ambient' else listener.cfg.stop_commands[0]
        now = time.time() - (60 if control == 'stale' else 0)
        listener._process_transcript(utterance, utterance_start_time=now, utterance_end_time=now,
                                     language=None, generation=listener._capture_generation,
                                     captured_during_tts=False, captured_tts_start_time=0)
        release.set()
        worker.join(3)
        assert not worker.is_alive()
        assert outcomes == ['interrupted' if interrupts else 'completed']
        assert completed == ([] if interrupts else [True])
        assert bool(listener.echo_detector._tts_start_time) is not interrupts
    finally:
        release.set()
        worker.join(3)
        assert not worker.is_alive()


@pytest.mark.parametrize('transition', ['replacement', 'playback'])
def test_delayed_preparation_stop_remains_bound_to_its_captured_request(playback, monkeypatch, transition):
    import threading
    import time
    from jarvis.listening import listener as module
    listener, engine = playback
    entered_first, release_first = threading.Event(), threading.Event()
    entered_second, release_second = threading.Event(), threading.Event()
    outcomes = []
    if isinstance(engine, speech.PiperTTS):
        target, method = engine._voice, 'synthesize'
    else:
        target, method = engine._model, 'generate'
    original = getattr(target, method)
    def held(text, *args, **kwargs):
        entered, release = (entered_first, release_first) if text == 'first' else (entered_second, release_second)
        entered.set()
        assert release.wait(5), 'Owned synthesis hand-off was not released'
        return original(text, *args, **kwargs)
    monkeypatch.setattr(target, method, held)
    original_detection = module.is_stop_command
    def hand_off(*args, **kwargs):
        release_first.set()
        assert entered_second.wait(3), 'Queued replacement did not start synthesis'
        return original_detection(*args, **kwargs)
    monkeypatch.setattr(module, 'is_stop_command', hand_off)
    engine.speak('first', terminal_callback=lambda result: outcomes.append(('first', result)))
    if transition == 'replacement':
        engine.speak('second', terminal_callback=lambda result: outcomes.append(('second', result)))
    else:
        started = listener.on_playback_started
        def hold_playback(request, duration):
            started(request, duration)
            entered_second.set()
            assert release_second.wait(5), 'Owned playback transition was not released'
        engine.set_playback_callbacks(hold_playback, listener.on_playback_finished)
    worker = threading.Thread(target=engine._run)
    worker.start()
    try:
        assert entered_first.wait(3)
        captured = time.time()
        listener._process_transcript(listener.cfg.stop_commands[0],
            utterance_start_time=captured, utterance_end_time=captured,
            captured_during_tts=False, captured_tts_start_time=0,
            generation=listener._capture_generation, language=None)
        release_second.set()
        worker.join(3)
        assert not worker.is_alive()
        if transition == 'replacement':
            assert outcomes == [('first', 'completed'), ('second', 'completed')]
            assert engine.get_last_spoken_text() == 'second'
        else:
            assert outcomes == [('first', 'interrupted')]
            assert engine.get_last_spoken_text() == 'first'
    finally:
        release_first.set()
        release_second.set()
        worker.join(3)
        assert not worker.is_alive()


def test_immediate_follow_up_starts_after_playback_releases_activity(playback, monkeypatch):
    from threading import Timer
    from types import SimpleNamespace

    from jarvis.listening import state_manager
    from jarvis.reply import engine as reply

    listener, engine = playback
    window = listener.state_manager
    window.echo_tolerance = 0

    def schedule(delay, callback):
        timer = Timer(delay, callback)
        timer.start = timer.run if delay == 0 else lambda: None
        return timer

    monkeypatch.setattr(state_manager, 'threading', SimpleNamespace(Timer=schedule))
    monkeypatch.setattr(reply, 'run_reply_engine', lambda *args, **kwargs: 'first')
    listener._dispatch_query('question', generation=listener._capture_generation, language=None)
    engine._run()

    assert window.is_hot_window_active()
    assert activity.get_jarvis_state().state is activity.JarvisState.LISTENING
