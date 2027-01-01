"""Verify model citations across three owned prose documents."""

import re

from evals.computer.reconcile import guarded_decision


class UnsupportedDestination(ValueError):
    """The chosen document does not end the chain."""


class UnsupportedCitation(ValueError):
    """A cited passage does not support the chain."""


def names(text):
    """Use distinctive capitalised words away from sentence starts."""
    return set(re.findall(r"(?<![.!?]) (?P<name>[A-Z][a-zA-Z]{2,})\b", text))


def passage_proof(goal, documents, target, citations):
    if len(documents) != 3 or set(citations) != set(documents):
        raise ValueError("Incomplete citations")
    passages = {
        (app, str(i)): line
        for app, text in documents.items()
        for i, line in enumerate(text.splitlines()[1:], 1)
    }
    terms = {key: names(line) for key, line in passages.items()}
    remaining = set(documents)
    frontier = names(goal)
    linked = {}
    while remaining:
        matches = [
            key
            for key, words in terms.items()
            if key[0] in remaining and words & frontier
        ]
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous reference")
        key = matches[0]
        app, index = key
        if (app == target) != (len(remaining) == 1):
            raise UnsupportedDestination
        if citations[app] != index:
            raise UnsupportedCitation
        linked[app] = passages[key]
        remaining.remove(app)
        frontier = terms[key]
    return {"row": linked[target], "linked": linked, "compared": list(linked.values())}


def prose_actor(titles, infer, cite, decide):
    target = citations = None

    def choose(goal, state, menu):
        nonlocal target, citations
        if target is None:
            target = infer(goal, titles)
            if target == "Cannot verify":
                return target
            if target not in titles:
                raise ValueError("Unknown document")
        docs = state["tables"]
        proof = None
        if set(docs) == set(titles):
            if citations is None:
                citations = cite(goal, target, state["documents"])
                if citations is None:
                    return "Cannot verify"
            proof = passage_proof(goal, docs, target, citations)
        return guarded_decision(
            goal, state, menu, titles, target, {"target": target}, proof, decide
        )

    return choose
