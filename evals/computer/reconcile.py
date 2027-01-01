"""Reconcile verified dispatch tables independently of the benchmark scorer."""

import re
from dataclasses import dataclass
from datetime import time

from evals.computer.dispatch import DOCS

RANKS = {
    "most crates": ("Crates", max),
    "fewest crates": ("Crates", min),
    "earliest arrival": ("Arrival", min),
    "latest arrival": ("Arrival", max),
    "longest delay": ("Delay minutes", max),
    "shortest delay": ("Delay minutes", min),
}
CAPACITY = "over capacity"
METRICS = {
    "larger shipment, most crates": "most crates",
    "smaller shipment, fewer crates": "fewest crates",
    "first arrival by clock time": "earliest arrival",
    "last arrival by clock time": "latest arrival",
    "more delayed, maximum delay minutes": "longest delay",
    "less delayed, minimum delay minutes": "shortest delay",
    "exceeded capacity": CAPACITY,
}
TARGETS = {doc.title: app for app, doc in DOCS.items()}


@dataclass(frozen=True)
class Query:
    target: str
    comparison: str
    group: str
    before: str


def targets_for(goal):
    words = set(re.findall(r"\w+", goal.casefold()))
    return [
        name for name in TARGETS if words.intersection(name.casefold().split())
    ] or list(TARGETS)


def comparison_text(goal, target):
    """Separate a scoped ranking from a preceding time or group filter."""
    terms = set(re.findall(r"\w+", " ".join(METRICS))) - set(target.casefold().split())
    clauses = [
        part.strip() for part in re.split(r"[,.;!?，。！？；]", goal) if part.strip()
    ]
    relevant = [
        part
        for part in clauses
        if terms.intersection(re.findall(r"\w+", part.casefold()))
    ]
    if len(relevant) == 1 and set(target.casefold().split()).intersection(
        re.findall(r"\w+", relevant[0].casefold())
    ):
        return relevant[0]
    return goal


def comparisons_for(text, target):
    """Ground a metric on shared vocabulary, keeping both directions available."""
    terms = set(re.findall(r"\w+", text.casefold())) - set(target.casefold().split())

    def field(key):
        return RANKS[key][0] if key in RANKS else key

    matched = {
        field(key)
        for label, key in METRICS.items()
        if terms.intersection(re.findall(r"\w+", label))
    }
    return {
        label: key for label, key in METRICS.items() if field(key) in matched
    } or METRICS


def cutoffs(goal):
    """Time literals supported by the English dispatch fixture."""
    times = {value: value for value in re.findall(r"\b[0-9]{2}:[0-9]{2}\b", goal)}
    if "noon" in re.findall(r"\w+", goal.casefold()):
        times["noon"] = "12:00"
    return times or {"none": "none"}


def minute(value):
    if not re.fullmatch(r"[0-9]{2}:[0-9]{2}", value):
        raise ValueError("Invalid arrival time")
    parsed = time.fromisoformat(value)
    return parsed.hour * 60 + parsed.minute


def table(app, text):
    """Only parse the row region. The adapter checks the complete fixture text."""
    doc = DOCS[app]
    lines = text.splitlines()
    if not lines or lines[0] != doc.header:
        raise ValueError("Missing records")
    separator = " | " if "|" in doc.header else ","
    columns = doc.header.split(separator)
    rows = {}
    for line in lines[1:]:
        if separator not in line and app == "MarkEdit":
            continue
        values = line.split(separator)
        if not all(values) or values[0] in rows:
            raise ValueError("Ambiguous row")
        fields = dict(zip(columns, values, strict=True))
        for key in ("Crates", "Delay minutes", "Crate capacity"):
            if key in fields:
                if not fields[key].isascii() or not fields[key].isdigit():
                    raise ValueError("Invalid count")
                fields[key] = int(fields[key])
        if "Arrival" in fields:
            minute(fields["Arrival"])
        rows[values[0]] = (line, fields)
    if not rows:
        raise ValueError("Empty table")
    return rows


def reconcile(query, documents):
    target = TARGETS[query.target]
    if target not in documents or "Console" not in documents:
        return None
    tables = {app: table(app, text) for app, text in documents.items()}
    log = tables["Console"]
    manifest = tables.get("CotEditor")
    roster = tables.get("MarkEdit")
    if manifest and manifest.keys() != log.keys():
        raise ValueError("Unmatched shipment")
    candidates = []
    cutoff = minute(query.before) if query.before != "none" else None
    for shipment, (line, event) in log.items():
        rows = {"Console": line}
        fields = event.copy()
        if manifest:
            rows["CotEditor"], cargo = manifest[shipment]
            fields.update(cargo)
        if roster:
            if event["Dock"] not in roster:
                raise ValueError("Unmatched dock")
            rows["MarkEdit"], duty = roster[event["Dock"]]
            fields.update(duty)
        if query.group != "all" and query.group not in fields.values():
            continue
        if cutoff is not None and minute(event["Arrival"]) >= cutoff:
            continue
        candidates.append((rows[target], fields))
    if not candidates:
        return None
    if query.comparison == CAPACITY:
        if not manifest or not roster:
            return None
        for _, fields in candidates:
            fields["Crates above capacity"] = (
                fields["Crates"] - fields["Crate capacity"]
            )
        winners = [pair for pair in candidates if pair[1]["Crates above capacity"] > 0]
    else:
        field, rank = RANKS[query.comparison]
        if field not in candidates[0][1]:
            return None
        extreme = rank(fields[field] for _, fields in candidates)
        winners = [pair for pair in candidates if pair[1][field] == extreme]
    if len(winners) != 1:
        raise ValueError("No unique match")
    return {
        "row": winners[0][0],
        "shipment": winners[0][1]["Shipment"],
        "compared": [fields for _, fields in candidates],
    }


def grounded_actor(infer, decide):
    """Pin request interpretation before page data. Rebuild proof before each action."""
    query = None

    def choose(goal, state, menu):
        nonlocal query
        if query is None:
            query = infer(goal)
            if (
                query.target not in TARGETS
                or query.comparison not in (*RANKS, CAPACITY)
                or query.group not in ["all", *re.findall(r"\w+", goal)]
            ):
                raise ValueError("Unsupported requirements")
            if set(cutoffs(goal).values()) != {query.before}:
                raise ValueError("Time restriction not grounded")
            if query.before != "none":
                minute(query.before)
        docs = state["documents"]
        if query.group == "all":
            words = set(re.findall(r"\w+", goal))
            for app, text in docs.items():
                for _, fields in table(app, text).values():
                    if words.intersection(fields.values()):
                        raise ValueError("Omitted literal restriction")
        proof = (
            None
            if query.group == "all" and set(docs) != set(DOCS)
            else reconcile(query, docs)
        )
        target = TARGETS[query.target]
        view = {**state, "requirements": vars(query), "target app": target}
        if state["selected"]:
            if (
                not proof
                or proof["row"] != state["selected"]
                or state["active"] != target
            ):
                raise ValueError("Selection does not match evidence")
            allowed = ["Done"]
        elif proof is None:
            allowed = [app for app in DOCS if app not in docs]
        elif state["active"] != target:
            allowed = [target]
        else:
            allowed = ["Select " + proof["row"]]
        if proof:
            view["evidence"] = proof
        options = [item for item in menu if item in allowed or item == "Cannot verify"]
        if not set(options).intersection(allowed):
            raise ValueError("No supported action")
        choice = decide(goal, view, options)
        if choice not in options:
            raise ValueError("Unsupported action")
        return choice

    return choose
