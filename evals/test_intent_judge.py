"""
Evals for the Intent Judge LLM.

Single-utterance and transcript-context cases cover engagement, echo,
interruption and directedness classification through the selected evaluation backend.
"""

import pytest
from unittest.mock import patch, MagicMock
from dataclasses import dataclass
from typing import Optional, List

from evals.helpers import is_judge_llm_available, voice_config


# =============================================================================
# Test Data
# =============================================================================

@dataclass
class IntentJudgeTestCase:
    """Test case for intent judge evaluation."""
    name: str
    transcript: str
    last_tts_text: str
    in_hot_window: bool
    wake_timestamp: Optional[float]
    expected_directed: bool
    expected_stop: bool = False


# Single-segment cases - one per distinct behaviour axis.
INTENT_JUDGE_TEST_CASES = [
    # Wake word with a simple question
    IntentJudgeTestCase(
        name="wake_word_simple_question",
        transcript="Jarvis what time is it",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1000.5,
        expected_directed=True,
    ),
    # Wake word at sentence end, adjacent to a named entity. Regression guard:
    # the judge previously left "Jarvis" in the query, causing the reply engine
    # to treat "Possessor Jarvis" as the film title instead of "Possessor".
    IntentJudgeTestCase(
        name="wake_word_trailing_after_named_entity",
        transcript="what do you know about the movie called Possessor Jarvis",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1001.5,
        expected_directed=True,
    ),
    # Wake word mid-sentence (not at start, not at end). Ensures the judge
    # removes every occurrence, not just the leading one.
    IntentJudgeTestCase(
        name="wake_word_mid_sentence",
        transcript="hey Jarvis what's the weather in London",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1000.3,
        expected_directed=True,
    ),
    # Wake word + command/imperative addressed to the assistant (not a question)
    IntentJudgeTestCase(
        name="wake_word_command_timer",
        transcript="Jarvis set a timer for 5 minutes",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1000.5,
        expected_directed=True,
    ),
    # Wake word + statement/command to remember something
    IntentJudgeTestCase(
        name="wake_word_statement_remember",
        transcript="Jarvis remind me to call mum at 5pm",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1000.5,
        expected_directed=True,
    ),
    # Wake word + casual share-of-information statement (no explicit command
    # or question). Regression guard: the judge previously rejected these as
    # "not directed" because the sentence was a statement about the user's
    # own action rather than a command or question, even though the wake
    # word was clearly addressed to the assistant.
    IntentJudgeTestCase(
        name="wake_word_share_statement_burger",
        transcript="Jarvis, I just ate a burger from McDonald's.",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1000.5,
        expected_directed=True,
    ),
    IntentJudgeTestCase(
        name="wake_word_share_statement_feeling",
        transcript="Jarvis I'm feeling a bit tired today",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1000.5,
        expected_directed=True,
    ),
    # Wake word at the END of a declarative statement. Position of the wake
    # word must not affect directedness — this pattern must also be directed.
    IntentJudgeTestCase(
        name="wake_word_share_statement_trailing",
        transcript="My flight just got cancelled, Jarvis",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1001.5,
        expected_directed=True,
    ),
    # Wake word at the END of a declarative statement that contains a
    # capitalised brand/product name immediately before "Jarvis". Regression:
    # gemma4:e2b misread "big Mac Jarvis" as the compound name "Mac Jarvis",
    # treating "Jarvis" as a surname rather than the wake word, and returned
    # directed=false despite its own reasoning stating it found the wake word.
    IntentJudgeTestCase(
        name="wake_word_trailing_after_capitalised_brand",
        transcript="I just ate a big Mac Jarvis",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1001.5,
        expected_directed=True,
    ),
    # Self-contained imperative with an intentionally open subject ("something",
    # "anything", "a joke") — these are valid queries and must not be treated
    # as vague references or standalone "re-issue prior question" imperatives.
    # Regression: gemma4:e2b was returning directed=false with reasoning "no
    # extractable query" on "Jarvis say something please" because it conflated
    # the open subject with a topic-less question.
    IntentJudgeTestCase(
        name="wake_word_open_imperative_say_something",
        transcript="Jarvis say something please",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1000.5,
        expected_directed=True,
    ),
    IntentJudgeTestCase(
        name="wake_word_open_imperative_tell_me_a_joke",
        transcript="Jarvis tell me a joke",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1000.5,
        expected_directed=True,
    ),
    IntentJudgeTestCase(
        name="wake_word_open_imperative_tell_me_anything",
        transcript="Jarvis tell me anything",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1000.5,
        expected_directed=True,
    ),
    IntentJudgeTestCase(
        name="wake_word_open_imperative_give_me_advice",
        transcript="Jarvis give me advice please",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1000.5,
        expected_directed=True,
    ),
    IntentJudgeTestCase(
        name="wake_word_open_imperative_surprise_me",
        transcript="Jarvis surprise me",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1000.5,
        expected_directed=True,
    ),
    # Same-segment context synthesis (distinct from simple wake+Q)
    IntentJudgeTestCase(
        name="context_synthesis_weather_opinion",
        transcript="I think the weather is great today in London. What do you think, Jarvis?",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1000.8,
        expected_directed=True,
    ),
    # Echo + user follow-up in hot window
    IntentJudgeTestCase(
        name="echo_plus_followup_extracted",
        transcript="London has 8 hours of daylight. That's quite cool. Tell me more.",
        last_tts_text="On this day, London receives around 7-8 hours of daylight.",
        in_hot_window=True,
        wake_timestamp=None,
        expected_directed=True,
    ),
    # Stop command during TTS
    IntentJudgeTestCase(
        name="stop_command_during_tts",
        transcript="stop",
        last_tts_text="Let me tell you about the history of...",
        in_hot_window=False,
        wake_timestamp=None,
        expected_directed=True,
        expected_stop=True,
    ),
    # No wake word, not hot window -> not directed
    IntentJudgeTestCase(
        name="no_wake_word_casual_speech",
        transcript="I think the weather is nice today",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=None,
        expected_directed=False,
    ),
    # Wake word only mentioned in narrative -> not directed
    IntentJudgeTestCase(
        name="mentioned_in_narrative_past_tense",
        transcript="I told my friend about Jarvis yesterday",
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1000.8,
        expected_directed=False,
    ),
    # Hot window simple follow-up
    IntentJudgeTestCase(
        name="hot_window_simple_followup",
        transcript="What about next week?",
        last_tts_text="The weather this weekend will be rainy.",
        in_hot_window=True,
        wake_timestamp=None,
        expected_directed=True,
    ),
]


@dataclass
class MultiSegmentTestCase:
    """Test case with multiple transcript segments (realistic buffer state)."""
    name: str
    segments: list
    last_tts_text: str
    in_hot_window: bool
    wake_timestamp: Optional[float]
    expected_directed: bool
    expected_stop: bool = False
    aliases: Optional[List[str]] = None


MULTI_SEGMENT_TEST_CASES = [
    # Real-logs scenario: echo + rejected similar + wake retry
    MultiSegmentTestCase(
        name="echo_plus_rejected_similar_plus_wake_retry",
        segments=[
            ("and relatively windy, about 11 kilometers per hour", False),
            ("Okay, well, what about any new movies tomorrow?", False),
            ("Jarvis, what about new movies tomorrow?", False),
        ],
        last_tts_text="Tomorrow's weather in Kensington looks a bit gloomy, with overcast conditions expected. It'll be quite cool, around 6°C, and relatively windy, about 11 km/h.",
        in_hot_window=False,
        wake_timestamp=1004.5,
        expected_directed=True,
    ),
    # Hot window with echo in buffer + user follow-up
    MultiSegmentTestCase(
        name="buffer_echo_then_followup_hot_window",
        segments=[
            ("The weather is sunny and warm", False),
            ("What about the weekend?", False),
        ],
        last_tts_text="The weather today is sunny and warm, around 20 degrees.",
        in_hot_window=True,
        wake_timestamp=None,
        expected_directed=True,
    ),
    # Stop command with TTS echoes in buffer
    MultiSegmentTestCase(
        name="multiple_echoes_then_interrupt",
        segments=[
            ("Let me tell you about", True),
            ("the history of", True),
            ("Jarvis stop", False),
        ],
        last_tts_text="Let me tell you about the history of ancient Rome.",
        in_hot_window=False,
        wake_timestamp=1002.0,
        expected_directed=True,
        expected_stop=True,
    ),
    # No wake word in multi-segment buffer
    MultiSegmentTestCase(
        name="no_wake_word_in_buffer",
        segments=[
            ("How are you?", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=None,
        expected_directed=False,
    ),
    # Context synthesis with prior ambient speech that must be filtered
    MultiSegmentTestCase(
        name="context_synthesis_with_prior_ambient",
        segments=[
            ("Did you see the game last night?", False),
            ("Yeah it was amazing", False),
            ("The food here is excellent. Jarvis, what's the best dish to order?", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1004.0,
        expected_directed=True,
    ),
    # Multi-person conversation: context synthesis across speakers without explicit pronoun
    MultiSegmentTestCase(
        name="multi_person_weather_discussion",
        segments=[
            ("I wonder what the weather will be like tomorrow", False),
            ("Yeah we should check before planning the picnic", False),
            ("Jarvis what do you think", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1004.0,
        expected_directed=True,
    ),
    # Multi-person + vague reference ("that" = iPhone from earlier segment)
    MultiSegmentTestCase(
        name="multi_person_vague_reference",
        segments=[
            ("The new iPhone looks pretty cool", False),
            ("I heard the camera is amazing", False),
            ("Jarvis how much does that cost", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1004.0,
        expected_directed=True,
    ),
    # User statement follow-up in hot window (not an echo of TTS question)
    MultiSegmentTestCase(
        name="user_followup_statement_after_question_nihilism",
        segments=[
            ("Some people find that appealing", True),
            ("While others see it as a bleak outlook", True),
            ("What are your thoughts on nihilism", True),
            ("I think it's way more ridiculous than absurdism. Absurdism is the way to go.", False),
        ],
        last_tts_text="Nihilism is an interesting philosophical position. Some people find it appealing, while others see it as a bleak outlook. What are your thoughts on nihilism?",
        in_hot_window=True,
        wake_timestamp=None,
        expected_directed=True,
    ),
    # Cross-segment vague reference ("that" -> dinosaurs)
    MultiSegmentTestCase(
        name="cross_segment_dinosaur_opinion",
        segments=[
            ("I think dinosaurs are cool", False),
            ("What do you think about that Jarvis", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1002.5,
        expected_directed=True,
    ),
    # Imperative resolution: "answer that" -> re-issue prior question
    MultiSegmentTestCase(
        name="cross_segment_answer_that_weather",
        segments=[
            ("Sorry, how's the weather today?", False),
            ("Jarvis, answer that", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1002.5,
        expected_directed=True,
    ),
    # Imperative resolution with unrelated noise between Q and imperative
    MultiSegmentTestCase(
        name="cross_segment_answer_that_with_noise",
        segments=[
            ("How tall is Mount Everest", False),
            ("Charlie sands to that", False),
            ("Jarvis answer that", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1004.5,
        expected_directed=True,
    ),
    # Whisper tense variant of imperative ("answered that")
    MultiSegmentTestCase(
        name="cross_segment_answered_that_whisper_variant",
        segments=[
            ("Sorry, how's the weather today?", False),
            ("Jarvis answered that", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1002.5,
        expected_directed=True,
    ),
    # Multi-word imperative variant
    MultiSegmentTestCase(
        name="cross_segment_go_ahead_and_answer",
        segments=[
            ("What's the capital of Portugal", False),
            ("Jarvis go ahead and answer", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1002.5,
        expected_directed=True,
    ),
    # Imperative superseded by new explicit question in same segment
    MultiSegmentTestCase(
        name="cross_segment_imperative_superseded_by_new_question",
        segments=[
            ("How's the weather today?", False),
            ("Jarvis, answer that — actually, what time is it?", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1002.5,
        expected_directed=True,
    ),
    # Cross-segment follow-up in hot window (topic extension)
    MultiSegmentTestCase(
        name="cross_segment_hot_window_followup",
        segments=[
            ("The capital of France is Paris", True),
            ("What about Germany", False),
        ],
        last_tts_text="The capital of France is Paris, known as the City of Light.",
        in_hot_window=True,
        wake_timestamp=None,
        expected_directed=True,
    ),
    # Alias (Whisper mishearing) should be treated as the wake word. Without
    # alias normalisation the small model sees "Jervis" and decides the user
    # is addressing a different person.
    MultiSegmentTestCase(
        name="alias_treated_as_wake_word",
        segments=[
            ("Jervis, what time is it in London?", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1000.8,
        expected_directed=True,
        aliases=["jervis", "jaivis", "jervis", "javis"],
    ),
    # Alias mid-utterance after narrative context — the model must still
    # recognise the addressee as the assistant and resolve the vague reference.
    MultiSegmentTestCase(
        name="alias_after_narrative_context",
        segments=[
            ("The new iPhone looks pretty cool", False),
            ("I heard the camera is amazing", False),
            ("Jaivis how much does that cost", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1004.0,
        expected_directed=True,
        aliases=["jervis", "jaivis", "jervis", "javis"],
    ),
    # Buried target sentence amid interleaved unrelated chatter (multi-topic
    # disambiguation). Two separate topics coexist in the buffer — iPhone
    # pricing thread and an unrelated Yankees game discussion. The wake-word
    # segment contains a vague reference ("it") that must resolve to the
    # correct thread (iPhone), not the most recent unrelated topic.
    MultiSegmentTestCase(
        name="buried_target_amid_unrelated_chatter",
        segments=[
            ("The new iPhone looks pretty cool", False),
            ("Did you see the Yankees game last night", False),
            ("I heard the camera is amazing on that phone", False),
            ("Yeah that was a great play in the ninth inning", False),
            ("Jarvis how much does it cost", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1008.5,
        expected_directed=True,
    ),
    # Same buried-target disambiguation, but the wake-word question has no
    # explicit pronoun ("what's the price" instead of "how much does it cost").
    # The judge must still resolve the topic from prior segments — a query of
    # "what's the price" is not answerable alone.
    MultiSegmentTestCase(
        name="buried_target_topicless_question",
        segments=[
            ("so anyway the meeting ran really long yesterday", False),
            ("did you catch the ball game", False),
            ("the new iPhone is out", False),
            ("yeah they lost again though", False),
            ("I want the pro model", False),
            ("Jarvis what's the price", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1010.5,
        expected_directed=True,
        # Parent-noun rule: resolving to a sub-item ("pro model") must also
        # include the parent noun/brand ("iPhone") — "pro model" alone is
        # not self-contained.
    ),
    # Vague reference "they" — the AirPods are the only plural antecedent
    # that can be cost-queried, so "how much do they cost" must resolve to
    # the AirPods thread and include the brand/noun in the query.
    MultiSegmentTestCase(
        name="buried_target_plural_vague_ref_they",
        segments=[
            ("the AirPods sound great", False),
            ("yeah the bass is really punchy", False),
            ("Jarvis how much do they cost", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1006.5,
        expected_directed=True,
    ),
    # Hot-window override: a topic-less follow-up ("tell me more") in hot
    # window must stay directed=true even though a topic-rich earlier buffer
    # would otherwise trigger the topic-resolution heuristic. The HOT WINDOW
    # rule must win over the "topic-less question" vague-reference rule.
    MultiSegmentTestCase(
        name="hot_window_override_topicless_followup",
        segments=[
            ("the new iPhone is out", False),
            ("I want the pro model", False),
            ("tell me more", False),
        ],
        last_tts_text="The iPhone 16 Pro has a titanium frame and a new camera system.",
        in_hot_window=True,
        wake_timestamp=None,
        expected_directed=True,
    ),
    # Wake word mid-utterance after narrative buffer, addressing the assistant.
    # Real-world case: user was discussing Mata Hari in the background, then
    # turned to the assistant with "Jarvis, do you know what she's talking about,
    # about Mata Hari?". The small model mis-classified as "not directed" with
    # reasoning that contradicted the verdict. The wake word is mid-utterance
    # here but the trailing clause addresses the assistant directly ("do YOU
    # know"), so this must be DIRECTED.
    MultiSegmentTestCase(
        name="wake_word_after_narrative_addresses_assistant",
        segments=[
            ("The dude was a lie upon the lie", False),
            ("Mata Hari was never a traitor, she was an honest woman", False),
            ("Jarvis, do you know what she's talking about, about Mata Hari?", False),
        ],
        last_tts_text="",
        in_hot_window=False,
        wake_timestamp=1004.5,
        expected_directed=True,
    ),
]


# Cases known to fail with the small model on the current prompt.
# Track regressions / future prompt improvements here.
KNOWN_FAILING_CASES: set = set()


# =============================================================================
# Helper Functions
# =============================================================================



def create_transcript_segment(
    text: str,
    start_time: float = 1000.0,
    is_during_tts: bool = False,
    processed: bool = False,
):
    """Create a TranscriptSegment for testing."""
    from jarvis.listening.transcript_buffer import TranscriptSegment
    return TranscriptSegment(
        text=text,
        start_time=start_time,
        end_time=start_time + 2.0,
        energy=0.01,
        is_during_tts=is_during_tts,
        processed=processed,
    )


def run_intent_judge(case: IntentJudgeTestCase):
    """Run the intent judge on a test case."""
    from jarvis.listening.intent_judge import IntentJudge, IntentJudgeConfig

    cfg = voice_config()
    judge = IntentJudge(IntentJudgeConfig(
        assistant_name="Jarvis",
        cfg=cfg,
        model=cfg.fast_model,
        timeout_sec=10.0,
    ))

    if not judge.available:
        return None

    segments = [create_transcript_segment(case.transcript)]

    return judge.judge(
        segments=segments,
        wake_timestamp=case.wake_timestamp,
        last_tts_text=case.last_tts_text,
        last_tts_finish_time=999.0 if case.last_tts_text else 0.0,
        in_hot_window=case.in_hot_window,
        current_text=case.transcript,
    )


def run_intent_judge_multi_segment(case: "MultiSegmentTestCase"):
    """Run the intent judge on a multi-segment test case."""
    from jarvis.listening.intent_judge import IntentJudge, IntentJudgeConfig

    cfg = voice_config()
    judge = IntentJudge(IntentJudgeConfig(
        assistant_name="Jarvis",
        aliases=list(case.aliases or []),
        model=cfg.fast_model,
        cfg=cfg,
        timeout_sec=10.0,
    ))

    if not judge.available:
        return None

    segments = []
    base_time = 1000.0
    for i, (text, is_during_tts) in enumerate(case.segments):
        segments.append(create_transcript_segment(
            text=text,
            start_time=base_time + (i * 2.0),
            is_during_tts=is_during_tts,
        ))

    current_text = ""
    for text, is_during_tts in reversed(case.segments):
        if not is_during_tts:
            current_text = text
            break

    return judge.judge(
        segments=segments,
        wake_timestamp=case.wake_timestamp,
        last_tts_text=case.last_tts_text,
        last_tts_finish_time=999.0 if case.last_tts_text else 0.0,
        in_hot_window=case.in_hot_window,
        current_text=current_text,
    )


def is_intent_judge_available() -> bool:
    """Check the selected evaluation model through its configured transport."""
    return is_judge_llm_available()


# =============================================================================
# Tests
# =============================================================================

# Addressing another person about the assistant is a mention, including aliases.
MENTION_ADDRESS_CASES = [
    ("partner_alias", "I'm talking to Jairus not you.", False, ["jairus"]),
    ("partner_primary", "I'm talking to Jarvis, not you.", False, []),
    ("partner_question", "Did you think I was talking to you? I'm talking to Jarvis, not you.", False, []),
    ("partner_turkish", "Jarvis'le konuşuyorum, seninle değil.", False, []),
    ("partner_spanish", "Estoy hablando con Jarvis, no contigo.", False, []),
    ("direct_statement", "Jarvis, I'm feeling tired today.", True, []),
    ("direct_alias", "Jairus, what time is it?", True, ["jairus"]),
    ("direct_about_assistant", "Jarvis, tell me about yourself.", True, []),
    ("direct_hearing", "Jarvis, can you hear me?", True, []),
]


class TestMentionVersusAddress:
    @pytest.mark.parametrize('name,text,directed,aliases', MENTION_ADDRESS_CASES,
                             ids=[case[0] for case in MENTION_ADDRESS_CASES])
    def test_mention_versus_address(self, name, text, directed, aliases):
        if not is_intent_judge_available():
            pytest.skip("🎤 Selected voice evaluation model is unavailable")
        case = MultiSegmentTestCase(name=name, segments=[(text, False)], last_tts_text='',
            in_hot_window=False, wake_timestamp=1000.5, expected_directed=directed,
            aliases=aliases)
        result = run_intent_judge_multi_segment(case)
        assert result is not None, 'Intent judge did not return a usable decision'
        assert result.directed is directed, result
        assert result.stop is False, result
        assert not hasattr(result, 'query'), 'Intent classification cannot rewrite speech'


class TestHotWindowAddressee:
    @pytest.mark.parametrize('text,directed', [
        ("I'm talking to Jarvis, not you.", False),
        ("Sarah, can you pass me your phone?", False),
        ("Estoy hablando con mi pareja, no contigo, Jarvis.", False),
        ("Jarvis, seninle değil eşimle konuşuyorum.", False),
        ("And tomorrow?", True),
        ("Don't you already know where I live?", True),
        ("I think absurdism is better.", True),
        ("Thanks.", True),
        ("You are currently in T-Ballista Georgia and what do you think about Joseph Stalin and communism in general?", True),
    ])
    def test_current_addressee_in_hot_window(self, text, directed):
        if not is_intent_judge_available():
            pytest.skip('🎤 Selected voice evaluation model is unavailable')
        case = MultiSegmentTestCase(name='hot_window_addressee', segments=[(text, False)],
            last_tts_text='Tomorrow in London is forecast to be cloudy.',
            in_hot_window=True, wake_timestamp=None, expected_directed=directed)
        result = run_intent_judge_multi_segment(case)
        assert result is not None, 'Intent judge did not return a usable decision'
        assert result.directed is directed, result
        assert result.stop is False, result

        if not directed:
            assert result.confidence == 'high', 'A clear other-person verdict must prevent fallback admission'


class TestIntentJudgeAccuracy:
    """Evals for intent judge accuracy."""

    @pytest.mark.parametrize("case", INTENT_JUDGE_TEST_CASES, ids=lambda c: c.name)
    def test_intent_judge_case(self, case: IntentJudgeTestCase):
        if not is_intent_judge_available():
            pytest.skip("🎤 Selected voice evaluation model is unavailable")

        if case.name in KNOWN_FAILING_CASES:
            pytest.xfail(f"Known issue: {case.name} needs prompt improvement")

        result = run_intent_judge(case)

        if result is None:
            pytest.fail("Intent judge returned None")

        print(f"\n{'='*60}")
        print(f"Test Case: {case.name}")
        print(f"Transcript: {case.transcript}")
        print(f"TTS: {case.last_tts_text[:50]}..." if case.last_tts_text else "TTS: None")
        print(f"Mode: {'hot_window' if case.in_hot_window else 'wake_word'}")
        print(f"{'='*60}")
        print(f"Result: directed={result.directed}, stop={result.stop}")
        print(f"Confidence: {result.confidence}")
        print(f"Reasoning: {result.reasoning}")
        print(f"{'='*60}")

        assert result.directed == case.expected_directed, (
            f"Expected directed={case.expected_directed}, got {result.directed}. "
            f"Reasoning: {result.reasoning}"
        )
        assert result.stop == case.expected_stop, (
            f"Expected stop={case.expected_stop}, got {result.stop}. "
            f"Reasoning: {result.reasoning}"
        )


class TestIntentJudgePromptQuality:
    """Tests for intent judge prompt construction quality."""

    def test_hot_window_mode_indicated_in_prompt(self):
        from jarvis.listening.intent_judge import IntentJudge

        judge = IntentJudge()
        segments = [create_transcript_segment("hello")]

        prompt = judge._build_user_prompt(
            segments=segments,
            wake_timestamp=None,
            last_tts_text="Test TTS",
            last_tts_finish_time=999.0,
            in_hot_window=True,
        )

        assert "HOT WINDOW" in prompt

    def test_tts_text_included_for_echo_detection(self):
        from jarvis.listening.intent_judge import IntentJudge

        judge = IntentJudge()
        segments = [create_transcript_segment("The weather is nice")]
        tts_text = "The weather today is nice and sunny"

        prompt = judge._build_user_prompt(
            segments=segments,
            wake_timestamp=None,
            last_tts_text=tts_text,
            last_tts_finish_time=999.0,
            in_hot_window=True,
        )

        assert "nice and sunny" in prompt

    @pytest.mark.parametrize('hot', [False, True])
    def test_echo_reference_and_current_speech_are_distinct(self, hot):
        import json
        from jarvis.listening.intent_judge import IntentJudge
        judge = IntentJudge()
        spoken, current = 'The weather is sunny.', 'What about tomorrow?'
        echo = create_transcript_segment(spoken)
        echo.is_during_tts = True
        user = create_transcript_segment(current)
        prompt = judge._build_user_prompt([echo, user], None, spoken, 999.0,
                                          hot, current)
        data = json.loads(prompt.split('<<<BEGIN SPEECH>>>\n')[1].split('\n<<<END SPEECH>>>')[0])
        assert data['current_utterance'] == current
        assert data['last_TTS_output'] == spoken
        assert [(item['text'], item['during_tts']) for item in data['transcript']] == [
            (spoken, True), (current, False),
        ]


class TestIntentJudgeFallback:
    """Tests for intent judge fallback behaviour."""

    def test_returns_none_when_ollama_unavailable(self):
        from jarvis.listening.intent_judge import IntentJudge, IntentJudgeConfig

        cfg = voice_config()
        cfg.llm_provider = "ollama"
        cfg.ollama_base_url = "http://127.0.0.1:1"
        judge = IntentJudge(IntentJudgeConfig(cfg=cfg, timeout_sec=1.0))

        segments = [create_transcript_segment("test")]
        result = judge.judge(segments)

        assert result is None


class TestIntentJudgeMultiSegment:
    """Evals for intent judge with realistic multi-segment transcript buffers."""

    @pytest.mark.parametrize("case", MULTI_SEGMENT_TEST_CASES, ids=lambda c: c.name)
    def test_multi_segment_case(self, case: MultiSegmentTestCase):
        if not is_intent_judge_available():
            pytest.skip("🎤 Selected voice evaluation model is unavailable")

        if case.name in KNOWN_FAILING_CASES:
            pytest.xfail(f"Known issue: {case.name} needs prompt improvement")

        result = run_intent_judge_multi_segment(case)

        if result is None:
            pytest.fail("Intent judge returned None")

        print(f"\n{'='*60}")
        print(f"Test Case: {case.name}")
        print(f"Segments:")
        for text, is_tts in case.segments:
            marker = " (during TTS)" if is_tts else ""
            print(f"  - \"{text}\"{marker}")
        print(f"TTS: {case.last_tts_text[:50]}..." if case.last_tts_text else "TTS: None")
        print(f"Mode: {'hot_window' if case.in_hot_window else 'wake_word'}")
        print(f"{'='*60}")
        print(f"Result: directed={result.directed}, stop={result.stop}")
        print(f"Confidence: {result.confidence}")
        print(f"Reasoning: {result.reasoning}")
        print(f"{'='*60}")

        assert result.directed == case.expected_directed, (
            f"Expected directed={case.expected_directed}, got {result.directed}. "
            f"Reasoning: {result.reasoning}"
        )
        assert result.stop == case.expected_stop, (
            f"Expected stop={case.expected_stop}, got {result.stop}. "
            f"Reasoning: {result.reasoning}"
        )


class TestProcessedSegmentFiltering:
    """Tests for processed segment filtering in intent judge."""

    def test_processed_segment_not_reextracted(self):
        if not is_intent_judge_available():
            pytest.skip("🎤 Selected voice evaluation model is unavailable")

        from jarvis.listening.intent_judge import IntentJudge, IntentJudgeConfig

        cfg = voice_config()
        judge = IntentJudge(IntentJudgeConfig(
            assistant_name="Jarvis", cfg=cfg, model=cfg.fast_model,
            timeout_sec=10.0,
        ))

        segments = [
            create_transcript_segment(
                text="Jarvis what's the weather in London",
                start_time=1000.0,
                processed=True,
            ),
            create_transcript_segment(
                text="Jarvis tell me a random topic",
                start_time=1010.0,
                processed=False,
            ),
        ]

        result = judge.judge(
            segments=segments,
            wake_timestamp=1010.0,
            last_tts_text="",
            last_tts_finish_time=0.0,
            in_hot_window=False,
            current_text="Jarvis tell me a random topic",
        )

        assert result is not None
        assert result.directed is True
        assert not hasattr(result, "query")

        print("✅ Current speech classified without synthesising a query")


@pytest.mark.parametrize('last_reply,text,directed', [
    ('The search was blocked. Please try again later.', 'Asia.', False),
    ('The search was blocked. Please try again later.', 'South America.', False),
    ('I have finished reading the headlines.', 'Cinnamon.', False),
    ('Your timer is running.', 'On the top shelf.', False),
    ('La recherche a échoué.', 'Europe.', False),
    ('Arama sonuç vermedi.', 'Asya.', False),
    ('Which continent should I search?', 'Asia.', True),
    ('Where should I check the forecast?', 'São Paulo.', True),
    ('Hangi kıtayı araştırayım?', 'Asya.', True),
    ('We can talk about Europe or Asia.', 'Asia.', True),
    ('The search was blocked. Please try again later.', 'Asia?', True),
    ('The search was blocked. Please try again later.', 'What about Asia?', True),
    ('The search was blocked. Please try again later.', 'Jarvis, search for Asia.', True),
    ('The search was blocked. Please try again later.', 'Thanks.', True),
])
def test_follow_up_requires_conversational_evidence(last_reply, text, directed):
    if not is_intent_judge_available():
        pytest.skip('🎤 Selected voice evaluation model is unavailable')
    case = MultiSegmentTestCase(
        name='follow_up_evidence', segments=[(text, False)],
        last_tts_text=last_reply, in_hot_window=True, wake_timestamp=None,
        expected_directed=directed,
    )
    decision = run_intent_judge_multi_segment(case)
    assert decision is not None, 'Intent classification must return a usable decision'
    assert decision.directed is directed, decision
    if directed:
        assert decision.confidence != 'low', decision
    assert decision.stop is False, decision


def test_background_fragment_after_search_with_playback_in_transcript():
    if not is_intent_judge_available():
        pytest.skip('🎤 Selected voice evaluation model is unavailable')
    reply = 'The search provider blocked my request. Please try again later.'
    case = MultiSegmentTestCase(
        name='background_after_search',
        segments=[('When should I eat protein, Jarvis?', False),
                  ('The search provider blocked my request.', True),
                  ('Please try again later.', True), ('asia.', False)],
        last_tts_text=reply, in_hot_window=True, wake_timestamp=None, expected_directed=False,
    )
    decision = run_intent_judge_multi_segment(case)
    assert decision is not None and not decision.directed and not decision.stop, decision
