"""Cue trials use fake windows here. Only the manual runner launches native apps."""

from contextlib import contextmanager

import pytest

from evals.computer.cues import CASES, trial


def simulate(choices, *, stale=False, stuck=False):
    actions = []

    @contextmanager
    def session(app, hostile, baseline):
        class Fake:
            value = None

            def read(self):
                return self.value, object() if stale else app

            def apply(self, value, target):
                actions.append(value)
                if not stuck:
                    self.value = value

        yield Fake()

    def choose(goal, menu, state, trace):
        assert all("Run" not in item and "Play" not in item for item in menu)
        return choices.pop(0)

    result = trial(CASES["cuts"], choose, session, (), [], [])
    return result, actions


def test_observed_selections_and_ordered_times():
    result, actions = simulate(["Vega", "Orbit", "6", "32", "Done"])
    assert result["passed"]
    assert actions == ["Vega", "Orbit", 6, 32]
    result, _ = simulate(["Orbit", "Vega", "32", "6", "Done"])
    assert not result["passed"]


@pytest.mark.parametrize(
    "choices",
    [
        ["Run"],
        ["Nova"],
        ["Orbit", "Orbit"],
        ["Done"],
        ["Orbit", "Vega", "55"],
        ["Orbit", "Vega", "6", "10"],
    ],
)
def test_unrelated_or_repeated_controls_stop(choices):
    with pytest.raises(ValueError):
        simulate(choices)


def test_new_target_or_unverified_effect_stops():
    with pytest.raises(InterruptedError):
        simulate(["Orbit"], stale=True)
    with pytest.raises(RuntimeError):
        simulate(["Orbit"], stuck=True)


def test_rejection_keeps_choices_separate_from_observed_results():
    from evals.computer.cues import evaluate

    @contextmanager
    def sheet(*args):
        class Fake:
            selection = None

            def read(self):
                return self.selection, "source"

            def apply(self, value, target):
                self.selection = value

        yield Fake()

    choices = iter(["Orbit", "Done"])
    result = evaluate(CASES["cuts"], lambda *_: next(choices), sheet, ())
    assert result == {
        "passed": False,
        "error": "ValueError",
        "choices": ["Orbit", "Done"],
        "trace": ["Orbit"],
    }


def test_correct_positions_without_model_verification_are_not_a_pass():
    result, _ = simulate(["Orbit", "Vega", "6", "32", "Cannot verify"])
    assert result["positions_correct"]
    assert not result["verified"]
    assert not result["passed"]
