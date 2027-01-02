"""Verify model citations across three owned prose documents."""

import re
from collections import Counter

from evals.computer.reconcile import guarded_decision
from evals.computer.withdrawal import confirmed_withdrawal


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
    words = re.findall(r"(?<![.!?。！？])\s([^\W\d_]{3,})\b", text)
    return {word for word in words if word[0].isupper()} | set(
        re.findall(r"「(\w{2,})」", text)
    )


def clauses(text):
    parts = re.split(r"\.(?=\s)|。", text, maxsplit=1)
    return tuple(part.strip() for part in parts) if len(parts) == 2 else (text, "")


def passages(documents):
    if len(documents) != 3:
        raise ValueError("Incomplete citations")
    return {
        (app, str(i)): line
        for app, text in documents.items()
        for i, line in enumerate(text.splitlines()[1:], 1)
    }


def cues(text):
    return {word[:5] for word in re.findall(r"\w{5,}", text.casefold())}


def implicit_start(goal, lines, answer):
    """Require independent descriptive overlap at both ends of a unique path."""
    ends = [key for key, line in lines.items() if line == answer]
    if len(ends) != 1 or not cues(goal) & cues(answer):
        raise UnsupportedCitation
    end = ends[0]
    terms = cues(goal) - cues(answer)
    counts = Counter(cue for line in lines.values() for cue in cues(line))
    terms = {term for term in terms if counts[term] == 1}
    starts = [
        key for key, line in lines.items() if key[0] != end[0] and terms & cues(line)
    ]
    if len(starts) != 1:
        raise MissingReference
    start = starts[0]
    shared = terms & cues(lines[start])
    word = next(
        w for w in re.findall(r"\w{5,}", lines[start]) if w.casefold()[:5] in shared
    )
    return start, word


def replacement(name, old, new):
    """Require a withdrawal tied to the old detail and a separate replacement."""
    first, rest = clauses(new)
    if not rest or name not in names(first):
        return False

    def numbers(text):
        return Counter(re.findall(r"\d+(?:[.,:]\d+)*", text))

    def details(text):
        return set(re.findall(r"\b(?:\d+|\w{4,})\b", text.casefold())) - {
            name.casefold()
        }

    previous = numbers(old)
    if previous:
        if previous != numbers(first) or not numbers(rest) or previous == numbers(rest):
            return False
    elif not (
        details(old)
        & details(first)
        - {
            word.casefold()
            for text in (old, first)
            for word in re.findall(rf"(\w+)\s+{re.escape(name)}\b", text)
        }
    ):
        return False
    if not details(rest) - details(old):
        return False

    if re.fullmatch(
        rf"(?:[A-Z]\w{{4,}} )?(?:[Ff]or|[Aa]t|[Oo]n) {re.escape(name)},? "
        r"(?:the )?(?:[\w-]+ ){1,4}(?:is|was) (?:withdrawn|cancelled|revoked|superseded)(?: (?:after|by) [\w ]+)?$",
        first,
    ):
        return True
    return confirmed_withdrawal(first + ".")


def chain(goal, documents, resolve):
    lines = passages(documents)
    remaining = set(documents)
    frontier = names(goal)
    answer = None
    if not frontier:
        answer = resolve(
            "reference", {"request": goal, "documents": documents}, list(lines.values())
        )
        key, word = implicit_start(goal, lines, answer)
        yield key, word, lines[key], ()
        remaining.remove(key[0])
        frontier = names(lines[key])
    while remaining:
        matches = [
            key
            for key, line in lines.items()
            if key[0] in remaining and names(line) & frontier
        ]
        if not matches:
            raise MissingReference
        alternatives = ()
        if len(matches) > 1:
            if len(remaining) != 1 or len(matches) != 2:
                raise AmbiguousReference
            alternatives = tuple(lines[k] for k in matches)
            common = frontier.intersection(*(names(line) for line in alternatives))
            if len(common) != 1 or len(set(alternatives)) != 2:
                raise AmbiguousReference
            name = next(iter(common))
            resolve(
                "revision",
                {"request": goal, "claims": alternatives},
                ["Explicit withdrawal with replacement"],
            )
            eligible = [
                k
                for k, other in (matches, matches[::-1])
                if replacement(name, lines[other], lines[k])
            ]
            if len(eligible) != 1:
                raise UnsupportedCitation
            key = eligible[0]
        else:
            key = matches[0]
        shared = names(lines[key]) & frontier
        if len(shared) != 1:
            raise AmbiguousReference
        if len(remaining) == 1 and answer is not None and lines[key] != answer:
            raise UnsupportedCitation
        yield key, next(iter(shared)), lines[key], alternatives
        remaining.remove(key[0])
        frontier = names(lines[key])


def passage_proof(links, target, citations):
    linked = {}
    compared = []
    cues = []
    for (app, index), name, line, alternatives in links:
        cues.append(name)
        if citations.get(app) != index:
            raise UnsupportedCitation
        linked[app] = line
        compared.extend(alternatives or (line,))
    if len(linked) != 3 or set(citations) != set(linked):
        raise ValueError("Incomplete citations")
    if next(reversed(linked)) != target:
        raise UnsupportedDestination
    return {
        "row": linked[target],
        "linked": linked,
        "compared": compared,
        "links": cues,
    }


class Declined(Exception):
    """An explicit model refusal ends the trial."""


def prose_actor(titles, infer, cite, decide, review):
    target = verified = None
    answers = {}
    refs = {}

    def resolve(mode, request, options):
        if mode not in answers:
            value = review(mode, request, options)
            if value == "Cannot verify":
                raise Declined
            if value not in options:
                raise UnsupportedCitation
            answers[mode] = value
        return answers[mode]

    def choose(goal, state, menu):
        nonlocal target, verified
        if target is None:
            target = infer(goal, titles)
            if target == "Cannot verify":
                return target
            if target not in titles:
                raise ValueError("Unknown document")
        docs = state["tables"]
        proof = None
        if verified is not None and docs != verified:
            raise ValueError("Changed evidence")
        if set(docs) == set(titles):
            links = []
            try:
                for link in chain(goal, docs, resolve):
                    (app, index), name, line, alternatives = link
                    if app not in refs:
                        cue = clauses(line)[0] if alternatives else name
                        ref = cite(app, cue, state["documents"][app])
                        if ref is None:
                            return "Cannot verify"
                        refs[app] = ref
                    if refs[app] != index:
                        raise UnsupportedCitation
                    links.append(link)
                linked = {key[0]: line for key, _, line, _ in links}
                endpoint = next(reversed(linked))
                if endpoint != target:
                    confirmed = resolve(
                        "destination",
                        {
                            "request": goal,
                            "documents": titles,
                            "evidence": linked,
                            "candidate": endpoint,
                        },
                        list(titles),
                    )
                    if confirmed != endpoint:
                        raise UnsupportedDestination
                    target = endpoint
            except Declined:
                return "Cannot verify"
            verified = docs.copy()
            proof = passage_proof(links, target, refs)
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
