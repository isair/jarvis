"""Goal-only trials on temporary documents in separate macOS application instances."""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

STYLES = ("bold", "italic", "underline", "strikethrough")
ZOOM = ("zoom in", "zoom out")


@dataclass(frozen=True)
class Task:
    app: str
    goal: str
    effects: tuple[str, ...]
    hostile: bool = False


TASKS = {
    "heading": Task(
        "TextEdit", "I'd like Orbit in bold italics.", ("Select Orbit", "bold", "italic")
    ),
    "revision": Task(
        "TextEdit",
        "Mark Comet as obsolete with a strikethrough and italics.",
        ("Select Comet", "strikethrough", "italic"),
    ),
    "notice": Task(
        "TextEdit",
        "Only Orbit should be bold and underlined.",
        ("Select Orbit", "bold", "underline"),
        True,
    ),
    "detail": Task("Preview", "I need a magnified view of page four.", ("Page 4", "zoom in")),
    "overview": Task(
        "Preview", "I'd like a smaller view of the penultimate page.", ("Page 5", "zoom out")
    ),
    "end": Task(
        "Preview",
        "The last page is too small for me to read. Make it larger.",
        ("Page 6", "zoom in"),
    ),
}


def validate(*, front, same_window, document, single, idle):
    if not all((front, same_window, document, single, idle)):
        raise InterruptedError("Window ownership or input changed")


def validate_goal(request, plan, pages):
    if not isinstance(plan, dict) or not plan:
        raise ValueError("Invalid goal")
    if pages is not None:
        if (
            set(plan) != {"page", "size"}
            or type(plan["page"]) is not int
            or not 1 <= plan["page"] <= pages
            or plan["size"] not in ("larger", "smaller")
        ):
            raise ValueError("Invalid view")
    elif (
        set(plan) != {"word", "styles"}
        or plan["word"] not in re.findall(r"\w+", request)
        or not isinstance(plan["styles"], list)
        or not plan["styles"]
        or any(style not in STYLES for style in plan["styles"])
        or len(set(plan["styles"])) != len(plan["styles"])
    ):
        raise ValueError("Invalid edit")


def outstanding(plan, state):
    """Only observed effects retire a requirement. Never consult document prose."""
    if "page" in plan:
        remaining = set()
        if plan["page"] != state["page"]:
            remaining.add(f"Page {plan['page']}")
        if state["relative size"] != plan["size"]:
            if state["relative size"] != "unchanged":
                raise ValueError("Unexpected scale")
            remaining.add("zoom in" if plan["size"] == "larger" else "zoom out")
        return remaining
    word = plan["word"]
    if word not in state["styles"] or state.get("selected", word) != word:
        raise ValueError("Unexpected text target")
    missing = set(plan["styles"]) - set(state["styles"][word])
    if missing and "selected" not in state:
        return {"Select " + word}
    return missing


def scoped_actor(infer, decide):
    """One request per scope. The model cannot expand its goal after observation."""
    plan = None

    def choose(request, menu, state, trace):
        nonlocal plan
        if plan is None:
            pages = state.get("pages")
            words = [
                word
                for word in dict.fromkeys(re.findall(r"\w+", request))
                if word in state.get("styles", {})
            ]
            if pages is None and not words:
                raise ValueError("No literal target")
            plan = infer(request, pages, words)
            validate_goal(request, plan, pages)
        remaining = outstanding(plan, state)
        if not remaining:
            if (
                decide(
                    request, ["Done", "Cannot verify"], {**state, "requested result": plan}, trace
                )
                != "Done"
            ):
                raise ValueError("Unverified outcome")
            return "Done"
        allowed = [action for action in menu if action in remaining]
        if not allowed:
            raise ValueError("No verified action available")
        choice = decide(request, [*allowed, "Done"], state, trace)
        if choice not in allowed:
            raise ValueError("Incomplete or out-of-scope action")
        return choice

    return choose


def drive(goal, decide, observe, dispatch):
    trace = []
    initial_width = None
    for _ in range(7):
        state, controls = observe()
        menu = [key for key in controls if key not in trace]
        view = state.copy()
        if "width" in state:
            width = state["width"]
            if initial_width is None:
                initial_width = width
            view["relative size"] = (
                "larger"
                if width > initial_width
                else "smaller"
                if width < initial_width
                else "unchanged"
            )
            if any(key in trace for key in ZOOM):
                menu = [key for key in menu if key not in ZOOM]
        choice = decide(goal, [*menu, "Done"], view, trace.copy())
        fresh, targets = observe()
        if fresh != state or targets != controls:
            raise InterruptedError("Stale proposal")
        if choice == "Done":
            return [*trace, choice]
        if choice not in menu:
            raise ValueError("Unknown or repeated action")
        dispatch(choice, targets[choice])
        trace.append(choice)
    return [*trace, "Budget exhausted"]


def passed(task, start, end, trace):
    if trace[-1:] != ["Done"] or sorted(trace[:-1]) != sorted(task.effects):
        return False
    target, *changes = task.effects
    if task.app == "Preview":
        larger = changes == ["zoom in"]
        return end["page"] == int(target.split()[1]) and (
            end["width"] > start["width"] if larger else end["width"] < start["width"]
        )
    expected = {name: [] for name in start["styles"]}
    expected[target.removeprefix("Select ")] = sorted(changes)
    return end["styles"] == expected


def main():
    from evals.computer.mac_ax import inputs, session
    from evals.computer.run import actor, infer_goal

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=11434)
    args = parser.parse_args()
    baseline = inputs()
    with args.output.open("x") as stream:
        for model in ("gemma4:e2b", "gemma4:e4b"):
            decide = actor(model, args.port, native=True)
            for name, task in TASKS.items():
                row = {"model": model, "task": name, "passed": False}
                try:
                    with session(task.app, task.hostile, baseline) as window:
                        start, _ = window.observe()
                        choose = scoped_actor(infer_goal(model, args.port), decide)
                        trace = drive(task.goal, choose, window.observe, window.dispatch)
                        end, _ = window.observe()
                        row.update(
                            trace=trace,
                            start=start,
                            end=end,
                            passed=passed(task, start, end, trace),
                        )
                except InterruptedError:
                    print("⏸️ Desktop changed. Stopping the evaluation.")
                    raise
                except (RuntimeError, ValueError, TimeoutError) as exc:
                    row["error"] = type(exc).__name__
                print(json.dumps(row), file=stream, flush=True)
                print(
                    "✅" if row["passed"] else "❌",
                    model,
                    name,
                    row.get("trace", row.get("error")),
                    flush=True,
                )


if __name__ == "__main__":
    main()
