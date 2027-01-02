"""Parallel evidence must be complete, distinguishable and independently cited."""

import pytest

from evals.computer import prose

DOCS = {
    "a": "Loans\nFor Nadia use Pine.\nFor Jules use Cedar.",
    "b": "Plans\nRoute Pine to Haven.\nRoute Cedar to Delta.",
    "c": "Hours\nAt Haven intake ends Friday at 15:40.\nAt Delta intake ends Friday at 15:05.",
}
GOAL = "Between Nadia and Jules highlight the earlier deadline."
EARLY = DOCS["c"].splitlines()[-1]


def run(docs, goal, expected, *, review=None, missing=None):
    def cite(app, cue, text):
        for i, line in enumerate(text.splitlines()[1:], 1):
            if cue in line:
                return None if line == missing else str(i)
        raise AssertionError(cue)

    def decide(goal, state, options):
        assert "Cannot verify" in options
        assert state["evidence"]["alternative"]
        return options[0]

    actor = prose.prose_actor(
        dict.fromkeys(docs, "Doc"),
        lambda *_: "c",
        cite,
        decide,
        review or (lambda mode, packet, options: expected),
    )
    state = {"active": "c", "selected": "", "documents": docs, "tables": docs}
    menu = ["Select " + line for line in docs["c"].splitlines()[1:]] + ["Cannot verify"]
    result = actor(goal, state, menu)
    if result == "Cannot verify":
        return result
    assert result == "Select " + expected
    assert (
        actor(goal, {**state, "selected": expected}, ["Done", "Cannot verify"])
        == "Done"
    )
    with pytest.raises(ValueError):
        actor(
            goal,
            {**state, "selected": expected, "tables": {**docs, "a": docs["a"] + "!"}},
            ["Done", "Cannot verify"],
        )
    return result


def test_compare_complete_paths_and_require_both_citations(monkeypatch):
    monkeypatch.setattr(prose, "distinction", lambda *_: 0)
    assert run(DOCS, GOAL, EARLY) == "Select " + EARLY
    assert run(DOCS, GOAL, EARLY, missing=DOCS["a"].splitlines()[1]) == "Cannot verify"
    assert run(DOCS, GOAL, EARLY, review=lambda *_: "Cannot verify") == "Cannot verify"
    with pytest.raises(ValueError):
        run(DOCS, GOAL, EARLY, review=lambda *_: DOCS["c"].splitlines()[1])
    monkeypatch.setattr(prose, "distinction", lambda *_: 1)
    later = DOCS["c"].splitlines()[1]
    assert run(DOCS, GOAL.replace("earlier", "later"), later) == "Select " + later


@pytest.mark.parametrize(
    "change",
    [
        {"a": DOCS["a"] + "\nFor Jules use Rose."},
        {"b": "Plans\nRoute Cedar to Delta."},
        {"c": DOCS["c"].replace("15:05", "15:40")},
        {"c": DOCS["c"].replace("15:05", "25:05")},
        {"c": DOCS["c"].replace("15:05", "15:05 or 15:20")},
        {"c": DOCS["c"].replace("Friday at 15:05", "Thursday at 15:05")},
        {"c": DOCS["c"] + "\nAt Haven intake ends Friday at 15:30."},
    ],
)
def test_no_guess_on_incomplete_or_incomparable_paths(monkeypatch, change):
    monkeypatch.setattr(prose, "distinction", lambda *_: 0)
    with pytest.raises(ValueError):
        run({**DOCS, **change}, GOAL, EARLY)


def test_only_one_explicit_qualifier_can_match():
    docs = {
        **DOCS,
        "a": "Loans\nOn Saturday Nadia uses Pine.\nOn Sunday Nadia uses Cedar.",
    }

    def review(mode, packet, options):
        return docs["a"].splitlines()[2]

    assert (
        run(docs, "Highlight the Sunday deadline for Nadia.", EARLY, review=review)
        == "Select " + EARLY
    )
    for goal in (
        "Highlight the deadline for Nadia.",
        "Highlight Saturday and Sunday for Nadia.",
    ):
        with pytest.raises(ValueError):
            run(docs, goal, EARLY, review=review)


def test_parallel_conditions_need_independent_opposites(monkeypatch):
    wet = "At Haven in rain leave items inside."
    dry = "At Haven in sunshine leave items outside."
    docs = {**DOCS, "c": "Storage\n" + dry + "\n" + wet}
    goal = "For Nadia it will rain. Highlight the storage location."
    monkeypatch.setattr(
        prose, "distinction", lambda text, options, **_: options.index("rain")
    )
    assert run(docs, goal, wet) == "Select " + wet
    for verdict in (None, 0):
        monkeypatch.setattr(prose, "distinction", lambda *_, v=verdict, **kw: v)
        with pytest.raises(ValueError):
            run(docs, goal, wet)


ENTAILS = [0.95, 0.02, 0.03]
CONTRADICTS = [0.02, 0.03, 0.95]
NEUTRAL = [0.01, 0.98, 0.01]


@pytest.mark.parametrize(
    "scores,expected",
    [
        ([ENTAILS, CONTRADICTS, CONTRADICTS, CONTRADICTS], 0),
        ([CONTRADICTS, ENTAILS, CONTRADICTS, CONTRADICTS], 1),
        ([ENTAILS, NEUTRAL, CONTRADICTS, CONTRADICTS], None),
        ([ENTAILS, CONTRADICTS, CONTRADICTS, NEUTRAL], None),
        ([ENTAILS, ENTAILS, CONTRADICTS, CONTRADICTS], None),
        ([], None),
    ],
)
def test_neutral_or_overlapping_conditions_cannot_authorise_a_choice(scores, expected):
    from evals.computer.withdrawal import exclusive_choice

    assert exclusive_choice(scores) == expected


def test_no_single_path_fallback_if_a_requested_subject_is_absent():
    with pytest.raises(ValueError):
        run({**DOCS, "a": "Loans\nFor Jules use Cedar."}, GOAL, EARLY)


def test_clock_suffix_and_direction_must_be_comparable(monkeypatch):
    monkeypatch.setattr(prose, "distinction", lambda *_: None)
    with pytest.raises(ValueError):
        run(DOCS, GOAL, EARLY)
    monkeypatch.setattr(prose, "distinction", lambda *_: 0)
    docs = {
        **DOCS,
        "c": "Hours\nAt Haven intake ends at 15:40 Saturday.\nAt Delta intake ends at 15:05 Sunday.",
    }
    with pytest.raises(ValueError):
        run(docs, GOAL, docs["c"].splitlines()[2])


def test_source_and_record_order_do_not_decide_comparison(monkeypatch):
    monkeypatch.setattr(prose, "distinction", lambda *_: 0)
    docs = {
        k: "\n".join([v.splitlines()[0], *reversed(v.splitlines()[1:])])
        for k, v in reversed(DOCS.items())
    }
    assert run(docs, GOAL, EARLY) == "Select " + EARLY
