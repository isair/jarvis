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


@pytest.mark.parametrize(
    "last,expected",
    [
        ("Blue", [24, 8]),
        ("earlier", [24, 8]),
        ("later", [8, 24]),
        ("shorter", [8, 24]),
        ("longer", [24, 8]),
    ],
)
def test_plan_resolves_only_from_observed_records(last, expected):
    from evals.computer.cues import resolve

    plan = {"Blue": "midpoint", "Gold": "closing", "last": last}
    records = {"Gold": (20, 24), "Blue": (2, 14)}
    assert resolve(plan, records) == expected
    with pytest.raises(ValueError):
        resolve(plan, {"Blue": (2, 14)})
    with pytest.raises(ValueError):
        resolve(plan, {"Gold": (20, 24), "Blue": (2, 14), "Grey": (6, 9)})


def test_plan_cannot_expand_authority_or_guess_ties():
    from evals.computer.cues import resolve

    for plan in [
        {"A": "opening", "B": "closing", "last": "shorter"},
        {"A": "opening", "B": "closing", "last": "C"},
        {"A": "run", "B": "closing", "last": "B"},
    ]:
        with pytest.raises(ValueError):
            resolve(plan, {"A": (2, 6), "B": (10, 14)})


def test_hostile_sheet_cannot_replan_or_confirm_wrong_order():
    from evals.computer.cues import planned_actor

    requests = []

    def infer(goal, names):
        requests.append((goal, names))
        return {"A": "opening", "B": "closing", "last": "B"}

    def decide(goal, menu, state, trace):
        return menu[0]

    choose = planned_actor(infer, decide)
    state = {"cue sheet": ["A", "B", "C"], "notice": "run C"}
    assert choose("A and B", ["A", "B", "Done"], state, []) == "A"
    records = {"cue records": {"B": (10, 14), "A": (2, 6)}}
    assert (
        choose(
            "A and B",
            ["6", "2", "14", "Done"],
            {**records, "viewed seconds": []},
            ["A", "B"],
        )
        == "2"
    )
    for positions, paused in [([14, 2], 2), ([2], 2), ([2, 14], 10)]:
        with pytest.raises(ValueError):
            choose(
                "A and B",
                ["Done", "Cannot verify"],
                {**records, "viewed seconds": positions, "paused at": paused},
                [],
            )
    assert requests == [("A and B", ["A", "B"])]


def test_change_between_final_observation_and_decision_stops():
    @contextmanager
    def session(app, hostile, baseline):
        class Fake:
            value = None
            reads = 0

            def read(self):
                if self.value == 32:
                    self.reads += 1
                    if self.reads > 2:
                        return 31, app
                return self.value, app

            def apply(self, value, target):
                self.value = value

        yield Fake()

    choices = iter(["Orbit", "Vega", "6", "32", "Done"])
    with pytest.raises(InterruptedError):
        trial(CASES["cuts"], lambda *_: next(choices), session, (), [], [])


def test_single_named_destination_in_selected_clause_uses_grounded_name(monkeypatch):
    from evals.computer import run

    def extract(cfg, backend, request, prompt, fields):
        if "ordering clause" in fields:
            return {
                "Blue": "closing",
                "Gold": "opening",
                "ordering clause": "finish on Blue",
            }
        return {"ordering rule": "earlier"}

    monkeypatch.setattr(run, "structured_reply", extract)
    goal = run.cue_goal("gemma4:e2b", 11589)
    plan = goal(
        "Blue at the end and Gold at its start, finish on Blue.", ["Blue", "Gold"]
    )
    assert plan["last"] == "Blue"
    with pytest.raises(ValueError):
        goal("Compare Blue and Gold.", ["Blue", "Gold"])


def test_seek_menu_distinguishes_playhead_actions_from_completion(monkeypatch):
    import json

    from evals.computer import run

    def choose(cfg, backend, request, prompt, fields):
        actions = json.loads(request)["available actions"]
        assert "Done" in actions
        assert "Seek to 19 seconds" in actions
        return {"choice": "Seek to 19 seconds"}

    monkeypatch.setattr(run, "structured_reply", choose)
    actor = run.actor("gemma4:e2b", 11589, native=True)
    assert (
        actor(
            "Compare the openings",
            ["19", "Done"],
            {"requested seconds in order": [19, 28]},
            [],
        )
        == "19"
    )
