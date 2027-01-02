"""Verify model citations across three owned prose documents."""

import re
from collections import Counter
from itertools import pairwise

from evals.computer.reconcile import guarded_decision
from evals.computer.withdrawal import confirmed_withdrawal, distinction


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


ORDER = ("Select the earlier one.", "Select the later one.")


def clock_choice(goal, ends):
    times = []
    frames = set()
    for _, name, line, _ in ends:
        stamps = re.findall(r"(?<!\w)(?:[01]\d|2[0-3]):[0-5]\d(?!\w)", line)
        if len(stamps) != 1 or re.search(r"\d", line.replace(stamps[0], "", 1)):
            raise AmbiguousReference
        times.append(stamps[0])
        before, after = line.split(stamps[0])
        frames.add(
            (
                before.replace(name, "#"),
                tuple(after.split()[:1]),
                frozenset(names(line) - {name}),
            )
        )
    if len(frames) != 1 or times[0] == times[1]:
        raise AmbiguousReference
    direction = distinction(goal, ORDER)
    if direction is None:
        raise AmbiguousReference
    return times.index(sorted(times)[direction])


def qualifier_choice(goal, paths):
    # Parallel statements must differ only in a qualifier and the alias.
    words = [
        re.sub(rf"\b{re.escape(path[1][1])}\b", "#", path[0][2]).split()
        for path in paths
    ]
    if len(words[0]) != len(words[1]):
        raise AmbiguousReference
    diffs = [pair for pair in zip(*words, strict=True) if pair[0] != pair[1]]
    if len(diffs) != 1:
        raise AmbiguousReference
    terms = set(re.findall(r"\w+", goal.casefold()))
    hits = [
        i
        for i, word in enumerate(diffs[0])
        if word.isalpha() and len(word) >= 3 and word.casefold() in terms
    ]
    if len(hits) != 1:
        raise AmbiguousReference
    return hits[0]


def condition_fragments(ends):
    # Require a common subject, distinct contexts and a shared action.
    rows = [line.split() for _, _, line, _ in ends]
    if any(re.search(r"[.!?。！？\d]", line[:-1]) for _, _, line, _ in ends):
        return None
    prefix = []
    for a, b in zip(*rows):
        if a != b:
            break
        prefix.append(a)
    if ends[0][1] not in prefix:
        return None
    tails = [row[len(prefix) :] for row in rows]
    if not all(tails):
        return None
    shared = set(pairwise(tails[0])) & set(pairwise(tails[1]))
    if not shared:
        return None
    contexts = []
    for tail in tails:
        stop = next(i for i, pair in enumerate(pairwise(tail)) if pair in shared)
        if not 1 <= stop <= 5:
            return None
        contexts.append(" ".join(tail[:stop]))
    return contexts


def paired_paths(goal, documents):
    """Recognise exactly two complete parallel paths through the same three sources."""
    lines = passages(documents)
    roots = names(goal)
    if not roots:
        return None
    if len(roots) > 2:
        raise AmbiguousReference
    # A capitalised qualifier may itself be a name candidate.
    matching = [names(line) & roots for line in lines.values() if names(line) & roots]
    if set().union(*matching) != roots:
        raise MissingReference
    qualified = (
        len(matching) == 2 and len(roots) == 2 and len(set.intersection(*matching)) == 1
    )
    if qualified:
        roots = set.intersection(*matching)
    paths = [([], roots)]
    for depth in range(3):
        expanded = []
        for path, frontier in paths:
            visited = {link[0][0] for link in path}
            for key, line in lines.items():
                terms = names(line)
                overlap = frontier & terms
                if key[0] in visited or not overlap:
                    continue
                if (
                    len(overlap) != 1
                    or (depth == 1 and len(terms) != 2)
                    or (depth == 0 and len(terms) not in (2, 3))
                ):
                    return None
                expanded.append((path + [(key, next(iter(overlap)), line, ())], terms))
            if not any(p[:-1] == path for p, _ in expanded):
                return None
        if len(expanded) > 2 or len({p[-1][0][0] for p, _ in expanded}) != 1:
            return None
        paths = expanded
    if len(paths) != 2:
        return None
    left, right = [p for p, _ in paths]
    distinct = [a[0] != b[0] for a, b in zip(left, right, strict=True)]
    starts, _, ends = zip(left, right, strict=True)
    if {link[1] for link in starts} != roots:
        return None
    if all(distinct) and all(left[i][1] != right[i][1] for i in (1, 2)):
        if len(roots) == 2:
            if any(len(names(link[2])) != 2 for link in starts):
                return None
            return (left, right), "comparison", clock_choice(goal, ends)
        return (left, right), "qualifier", qualifier_choice(goal, (left, right))
    if (
        distinct == [False, False, True]
        and ends[0][1] == ends[1][1]
        and not qualified
        and all(names(e[2]) == {e[1]} for e in ends)
    ):
        contexts = condition_fragments(ends)
        if not contexts:
            return None
        choice = distinction(goal, contexts, exclusive=True)
        if choice is not None:
            return (left, right), "condition", choice
    return None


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

    def verify(path, documents, mode=None, condition=None):
        links = []
        for link in path:
            (app, index), name, line, alternatives = link
            key = (app, index)
            if key not in refs:
                cue = name
                if mode == "qualifier" and not links:
                    cue = path[1][1]
                if alternatives:
                    cue = clauses(line)[0]
                if mode == "condition" and len(links) == 2:
                    cue = condition
                ref = cite(app, cue, documents[app])
                if ref is None:
                    raise Declined
                if ref != index:
                    raise UnsupportedCitation
                refs[key] = ref
            links.append(link)
        return links

    def select_path(goal, docs, documents):
        pair = paired_paths(goal, docs)
        if pair is None:
            return verify(chain(goal, docs, resolve), documents), None
        paths, mode, winner = pair
        fragments = (
            condition_fragments([p[-1] for p in paths]) if mode == "condition" else None
        )
        for i, path in enumerate(paths):
            verify(path, documents, mode, fragments[i] if fragments else None)
        position = 0 if mode == "qualifier" else -1
        candidates = [path[position][2] for path in paths]
        chosen = resolve(mode, {"request": goal, "passages": candidates}, candidates)
        if chosen != candidates[winner]:
            raise UnsupportedCitation
        return paths[winner], {key[0]: line for key, _, line, _ in paths[1 - winner]}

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
        if verified is not None and (goal, docs, state["documents"]) != verified:
            raise ValueError("Changed evidence")
        if set(docs) == set(titles):
            try:
                links, alternative = select_path(goal, docs, state["documents"])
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
            verified = (goal, docs.copy(), state["documents"].copy())
            proof = passage_proof(
                links, target, {key[0]: refs[key] for key, _, _, _ in links}
            )
            if alternative:
                proof["alternative"] = alternative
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
