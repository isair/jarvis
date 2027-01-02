"""Evidence checks for new subjects, destinations and competing accounts."""

import pytest

from evals.computer.prose import (
    UnsupportedCitation,
    UnsupportedDestination,
    prose_actor,
)

TITLES = {"a": "Bookings", "b": "Run sheet", "c": "Delivery notes"}
GOAL = "Highlight the delivery details for Maren."
BASE = {
    "a": "Bookings\nOur client Maren works under the name Elm.\nAsk Rob about Cypress.",
    "b": "Run sheet\nThe Elm show is at Haven.\nWe scheduled Cypress at Edge.",
    "c": "Delivery notes\nAt Haven take the parcels to reception.\nAt Edge take them to the box office.",
}
REVISION = "For Haven the reception arrangement was revoked. Deliver to the loading bay instead."


def play(docs, goal=GOAL, *, initial="a", answer="c", revision=REVISION, implicit=None):
    def cite(app, name, text):
        if app == "c" and revision in text:
            return str(text.splitlines().index(revision))
        return "1"

    def review(mode, request, options):
        if mode == "destination":
            return answer
        if mode == "reference":
            return implicit
        if mode == "revision":
            return (
                "Cannot verify"
                if revision == "Cannot verify"
                else "Explicit withdrawal with replacement"
            )
        pytest.fail(mode)

    def decide(goal, view, menu):
        if len(docs["c"].splitlines()) > 3:
            assert BASE["c"].splitlines()[1] in view["evidence"]["compared"]
        return menu[0]

    choose = prose_actor(TITLES, lambda *_: initial, cite, decide, review)
    state = {"active": "c", "selected": "", "tables": docs, "documents": docs}
    return choose(
        goal,
        state,
        ["Select " + line for line in docs["c"].splitlines()[1:]] + ["Cannot verify"],
    )


def test_destination_change_requires_consent_and_full_evidence():
    assert play(BASE) == "Select At Haven take the parcels to reception."
    assert play(BASE, answer="Cannot verify") == "Cannot verify"
    with pytest.raises(UnsupportedDestination):
        play(BASE, answer="b")


def test_implicit_subject_needs_independent_support_on_both_ends():
    docs = {
        **BASE,
        "a": "Bookings\nThe photographer signed as Elm.\nOur author uses Cypress.",
    }
    goal = "Highlight the parcels instruction for the photographer."
    assert play(docs, goal, implicit=BASE["c"].splitlines()[1]).startswith(
        "Select At Haven"
    )
    with pytest.raises(ValueError):
        play(docs, goal, implicit=BASE["c"].splitlines()[2])
    with pytest.raises(ValueError):
        play(
            docs,
            goal.replace("photographer", "sculptor"),
            implicit=BASE["c"].splitlines()[1],
        )


def test_revision_requires_explicit_replacement_even_in_reverse_order():
    lines = BASE["c"].splitlines()
    for rows in ([*lines[1:], REVISION], [REVISION, *lines[1:]]):
        docs = {**BASE, "c": "Delivery notes\n" + "\n".join(rows)}
        assert play(docs) == "Select " + REVISION
        assert play(docs, revision="Cannot verify") == "Cannot verify"


@pytest.mark.parametrize(
    "extra",
    [
        "At Haven use the loading bay for parcels.",
        "At Haven the reception arrangement was not cancelled. Deliver as usual.",
        "At Haven the reception arrangement was cancelled.",
        "At Haven the unrelated picnic was cancelled. Deliver elsewhere.",
        "At Haven use reception. Both claims have equal priority.",
    ],
)
def test_model_cannot_authorise_an_unsupported_revision(extra):
    docs = {**BASE, "c": BASE["c"] + "\n" + extra}
    assert play(docs, revision="Cannot verify") == "Cannot verify"
    with pytest.raises(UnsupportedCitation):
        play(docs, revision=extra)


def test_common_subject_words_do_not_override_a_distinctive_description():
    docs = {
        **BASE,
        "a": "Bookings\nThe photographer signed as Elm.\nOur author uses Cypress.",
        "b": "Shows\nThe Elm performance is at Haven.\nThe Cypress performance is at Edge.",
    }
    goal = "Highlight the parcels instruction for the performance by the photographer."
    assert play(docs, goal, implicit=BASE["c"].splitlines()[1]).startswith(
        "Select At Haven"
    )
    with pytest.raises(ValueError):
        play(
            {**docs, "a": docs["a"].replace("author", "photographer")},
            goal,
            implicit=BASE["c"].splitlines()[1],
        )


def test_cancelling_a_different_quantity_does_not_resolve_a_dispute():
    docs = {
        **BASE,
        "c": "Delivery notes\nFor Haven send 51 tickets.\nFor Haven the order for 27 tickets was cancelled. Send 32 tickets.",
    }
    with pytest.raises(UnsupportedCitation):
        play(docs, revision=docs["c"].splitlines()[-1])


def test_model_cannot_authorise_ambiguous_or_conditional_cancellation():
    for first in (
        "If the reception for Haven was cancelled",
        "The statement that reception at Haven was cancelled",
    ):
        extra = first + ". Use the garden."
        with pytest.raises(UnsupportedCitation):
            play({**BASE, "c": BASE["c"] + "\n" + extra}, revision=extra)


def test_revision_requires_a_separate_exact_citation():
    docs = {**BASE, "c": BASE["c"] + "\n" + REVISION}
    state = {"active": "c", "selected": "", "tables": docs, "documents": docs}

    def choose_with(quote):
        choose = prose_actor(
            TITLES,
            lambda *_: "c",
            lambda app, *_: quote if app == "c" else "1",
            lambda goal, state, menu: menu[0],
            lambda mode, request, options: options[0],
        )
        return choose(GOAL, state, ["Select " + REVISION, "Cannot verify"])

    assert choose_with(None) == "Cannot verify"
    with pytest.raises(UnsupportedCitation):
        choose_with("1")
    assert choose_with("3") == "Select " + REVISION
