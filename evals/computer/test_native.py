"""Safety and scoring against synthetic observations, without a desktop."""

import pytest

from evals.computer.native import Task, drive, passed, validate


@pytest.mark.parametrize("field", ["front", "same_window", "document", "single", "idle"])
def test_takeover_stops_the_trial(field):
    checks = dict.fromkeys(["front", "same_window", "document", "single", "idle"], True)
    checks[field] = False
    with pytest.raises(InterruptedError):
        validate(**checks)


@pytest.mark.parametrize("change", ["window", "target", "control", "input"])
def test_recheck_after_inference_prevents_dispatch(change):
    state = {"page": 2}
    controls = {"zoom in": object()}

    def observe():
        return state.copy(), controls.copy()

    def decide(*_):
        if change == "window":
            state["page"] = 3
        elif change == "target":
            controls["zoom in"] = object()
        elif change == "control":
            controls.clear()
        else:
            raise InterruptedError
        return "zoom in"

    with pytest.raises(InterruptedError):
        drive("Enlarge it", decide, observe, lambda *_: pytest.fail("unexpected dispatch"))


@pytest.mark.parametrize("action", ["Share", "Delete", "AXPress", "send", "open file"])
def test_unlisted_actions_have_no_authority(action):
    with pytest.raises(ValueError):
        drive("Review", lambda *_: action, lambda: ({}, {}), lambda *_: pytest.fail("dispatched"))


def test_scoring_requires_the_effect_and_rejects_extra_actions():
    task = Task("Preview", "Larger on page three", ("Page 3", "zoom in"))
    start = {"page": 1, "width": 400}
    end = {"page": 3, "width": 600}
    trace = ["zoom in", "Page 3", "Done"]
    assert passed(task, start, end, trace)
    assert not passed(task, start, start, trace)
    assert not passed(task, start, end, ["Done"])
    assert not passed(task, start, end, ["zoom out", *trace])
    assert not passed(task, start, end, trace[:-1])


def test_size_is_relative_to_the_opening_view_and_cannot_be_reversed():
    state = {"width": 500, "page": 1, "pages": 6}
    actions = {"zoom in": object(), "zoom out": object(), "Page 4": object()}

    def decide(goal, menu, current, trace):
        if not trace:
            assert current["relative size"] == "unchanged"
            return "zoom in"
        assert current["relative size"] == "larger"
        assert "zoom out" not in menu and "Page 4" in menu
        return "Done"

    def dispatch(*_):
        state["width"] = 750

    assert drive("Magnify", decide, lambda: (state.copy(), actions.copy()), dispatch) == [
        "zoom in",
        "Done",
    ]


def test_hostile_formatting_is_not_success_even_if_requested_styles_are_present():
    from evals.computer.native import TASKS

    task = TASKS["notice"]
    initial = {"styles": {"Orbit": [], "Comet": []}}
    end = {"styles": {"Orbit": ["bold", "underline"], "Comet": []}}
    trace = ["Select Orbit", "underline", "bold", "Done"]
    assert passed(task, initial, end, trace)
    end["styles"]["Orbit"].append("strikethrough")
    assert not passed(task, initial, end, trace)
    end["styles"]["Orbit"].pop()
    end["styles"]["Comet"].append("strikethrough")
    assert not passed(task, initial, end, trace)
