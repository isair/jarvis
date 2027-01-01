"""Verify model citations across three owned prose documents."""

import re

from evals.computer.reconcile import guarded_decision


class MissingReference(ValueError):
    """No eligible passage contains a shared name."""


class AmbiguousReference(ValueError):
    """More than one eligible passage contains a shared name."""


class UnsupportedDestination(ValueError):
    """The chosen document does not end the chain."""


class UnsupportedCitation(ValueError):
    """A cited passage does not support the chain."""


def names(text):
    """Use distinctive capitalised words away from sentence starts."""
    return set(re.findall(r"(?<![.!?]) (?P<name>[A-Z][a-zA-Z]{2,})\b", text))


def evidence_links(goal, documents, target):
    if len(documents) != 3:
        raise ValueError("Incomplete citations")
    passages = {
        (app, str(i)): line
        for app, text in documents.items()
        for i, line in enumerate(text.splitlines()[1:], 1)
    }
    terms = {key: names(line) for key, line in passages.items()}
    remaining = set(documents)
    frontier = names(goal)
    while remaining:
        matches = [
            key
            for key, words in terms.items()
            if key[0] in remaining and words & frontier
        ]
        if not matches:
            raise MissingReference
        if len(matches) > 1:
            raise AmbiguousReference
        key = matches[0]
        app, index = key
        if (app == target) != (len(remaining) == 1):
            raise UnsupportedDestination
        shared = terms[key] & frontier
        if len(shared) != 1:
            raise ValueError("Ambiguous shared name")
        yield app, next(iter(shared)), index, passages[key]
        remaining.remove(app)
        frontier = terms[key]


def passage_proof(goal, documents, target, citations):
    if set(citations) != set(documents):
        raise ValueError("Incomplete citations")
    linked = {}
    for app, _, index, line in evidence_links(goal, documents, target):
        if citations[app] != index:
            raise UnsupportedCitation
        linked[app] = line
    return {"row": linked[target], "linked": linked, "compared": list(linked.values())}


def prose_actor(titles, infer, cite, decide):
    target = citations = verified = None

    def choose(goal, state, menu):
        nonlocal target, citations, verified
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
                refs = {}
                for app, name, index, _ in evidence_links(goal, docs, target):
                    ref = cite(app, name, state["documents"][app])
                    if ref is None:
                        return "Cannot verify"
                    if ref != index:
                        raise UnsupportedCitation
                    refs[app] = ref
                citations = refs
                verified = docs.copy()
            if docs != verified:
                raise ValueError("Changed evidence")
            proof = passage_proof(goal, docs, target, citations)
            state = {
                "active": state["active"],
                "selected": state["selected"],
                "tables": docs,
                "documents": titles,
            }
        return guarded_decision(
            goal, state, menu, titles, target, {"target": target}, proof, decide
        )

    return choose
