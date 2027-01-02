"""Translate a request against catalogue metadata and guard table decisions."""

import re
from dataclasses import asdict, dataclass

from evals.computer.tables import Metric, Query, columns, minute, reconcile, table


@dataclass(frozen=True)
class Catalogue:
    titles: dict[str, str]
    headers: dict[str, str]

    vocabulary: dict[str, Metric] | None = None

    @property
    def fields(self):
        return sorted(
            {name for header in self.headers.values() for name in columns(header)}
        )

    def targets_for(self, goal):
        words = tokens(goal)
        return [
            title for title in self.titles.values() if words & tokens(title)
        ] or list(self.titles.values())

    def comparison_text(self, goal, target):
        terms = tokens(" ".join(self.vocabulary or self.fields)) - tokens(target)
        clauses = [
            part.strip()
            for part in re.split(r"[,.;!?，。！？；]", goal)
            if part.strip()
        ]
        relevant = [part for part in clauses if terms & tokens(part)]
        if len(relevant) == 1 and tokens(target) & tokens(relevant[0]):
            return relevant[0]
        return goal

    def comparisons_for(self, text, target):
        terms = tokens(text) - tokens(target)
        if self.vocabulary:
            matched = {
                m.column
                for label, m in self.vocabulary.items()
                if terms & tokens(label)
            }
            return {
                label: m for label, m in self.vocabulary.items() if m.column in matched
            } or self.vocabulary
        fields = [name for name in self.fields if terms & tokens(name)] or self.fields
        options = {}
        for field in fields:
            options["highest, latest, maximum " + field] = Metric(field, "max")
            options["lowest, earliest, minimum " + field] = Metric(field, "min")
        if len(fields) > 1:
            options["one measurement exceeds another"] = None
        return options


def tokens(value):
    return set(re.findall(r"\w+", value.casefold()))


def cutoffs(goal):
    times = {value: value for value in re.findall(r"\b[0-9]{2}:[0-9]{2}\b", goal)}
    if "noon" in tokens(goal):
        times["noon"] = "12:00"
    return times or {"none": "none"}


def requirements(goal, catalogue, ask):
    """All calls see request text and trusted headers only."""

    def classify(text, prompt, fields):
        result = ask(
            text,
            prompt,
            {
                key: {"type": "string", "enum": choices}
                for key, choices in fields.items()
            },
        )
        if any(result.get(key) not in choices for key, choices in fields.items()):
            raise ValueError("Unrecognised requirement")
        return result

    target = classify(
        goal,
        "Which document contains the exact row the user wants highlighted? Match the document noun.",
        {"target": catalogue.targets_for(goal)},
    )["target"]
    text = catalogue.comparison_text(goal, target)
    choices = catalogue.comparisons_for(text, target)
    label = classify(
        text,
        "Pick the comparison the user expressed. Match the comparative adjective or limit condition. Ignore the output document.",
        {"comparison": list(choices)},
    )["comparison"]
    metric = choices[label]
    if metric is None:
        operands = classify(
            text,
            "Identify the measured quantity and the limit it exceeds.",
            {"quantity": catalogue.fields, "limit": catalogue.fields},
        )
        metric = Metric(operands["quantity"], "over", operands["limit"])
    times = cutoffs(goal)
    bounds = classify(
        goal,
        "Extract restrictions only. Copy the capitalised proper name of a group, place or person. Ignore the opening verb. If absent choose all. "
        "Copy the exclusive time cutoff when present.",
        {
            "proper name": list(
                dict.fromkeys(
                    [
                        "all",
                        *[w for w in re.findall(r"\w+", goal)[1:] if w[0].isupper()],
                    ]
                )
            ),
            "before": list(times),
        },
    )
    return Query(
        next(app for app, name in catalogue.titles.items() if name == target),
        metric,
        bounds["proper name"],
        times[bounds["before"]],
    )


def grounded_actor(catalogue, infer, decide):
    """Pin the interpretation and repeat the comparison before confirmation."""
    query = None

    def choose(goal, state, menu):
        nonlocal query
        if query is None:
            query = infer(goal)
            metric = query.comparison
            if (
                query.target not in catalogue.headers
                or metric.column not in catalogue.fields
                or metric.operation not in ("min", "max", "over")
                or (
                    metric.operation == "over"
                    and (
                        metric.other not in catalogue.fields
                        or metric.column == metric.other
                    )
                )
                or query.group not in ["all", *re.findall(r"\w+", goal)]
                or set(cutoffs(goal).values()) != {query.before}
            ):
                raise ValueError("Unsupported requirements")
            if query.before != "none":
                minute(query.before)
        docs = state["tables"]
        if query.group == "all":
            for app, text in docs.items():
                for _, fields in table(catalogue.headers[app], text):
                    if tokens(goal).intersection(
                        value.casefold() for value in fields.values()
                    ):
                        raise ValueError("Omitted literal restriction")
        proof = (
            None
            if query.group == "all" and set(docs) != set(catalogue.headers)
            else reconcile(query, docs, catalogue.headers)
        )
        target = query.target
        return guarded_decision(
            goal, state, menu, catalogue.titles, target, asdict(query), proof, decide
        )

    return choose


def guarded_decision(goal, state, menu, titles, target, requirements, proof, decide):
    """Require evidence, exact native readback and an explicit model decision."""
    docs = state["tables"]
    view = {**state, "requirements": requirements, "target app": target}
    del view["tables"]
    if state["selected"]:
        if not proof or proof["row"] != state["selected"] or state["active"] != target:
            raise ValueError("Selection does not match evidence")
        active = state["active"]
        view = {
            "requirements": requirements,
            "evidence": {
                k: proof[k] for k in ("linked", "compared", "alternative") if k in proof
            },
            "expected": {
                "app": target,
                "document": titles[target],
                "row": proof["row"],
            },
            "observed": {
                "app": active,
                "document": titles[active],
                "row": state["selected"],
            },
        }
        allowed = ["Done"]
    elif proof is None:
        allowed = [app for app in titles if app not in docs]
    elif state["active"] != target:
        allowed = [target]
    else:
        allowed = ["Select " + proof["row"]]
    if proof and not state["selected"]:
        view["evidence"] = proof
    options = [item for item in menu if item in allowed or item == "Cannot verify"]
    if not set(options).intersection(allowed):
        raise ValueError("No supported action")
    choice = decide(goal, view, options)
    if choice not in options:
        raise ValueError("Unsupported action")
    return choice
