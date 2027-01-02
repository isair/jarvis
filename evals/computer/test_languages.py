"""Check the new benchmark against independent passage references."""

import pytest

from evals.computer.languages import SUITES
from evals.computer.prose import names


@pytest.mark.parametrize(
    "dataset,target,expected",
    [
        ("orchard", "MarkEdit", (2, None, 0)),
        ("tour", "CotEditor", (0, None, 3)),
        ("ferry", "Console", (3, None, 1)),
        ("kiln", "MarkEdit", (1, None, 4)),
    ],
)
def test_blind_multilingual_cases(dataset, target, expected):
    docs, cases = SUITES[dataset]
    assert len(cases) == 3
    assert any(not c.goal.isascii() for c in cases.values())
    for case, index in zip(cases.values(), expected, strict=True):
        assert (case.target, case.index) == (target, index)
        assert case.sources == set(docs)
        assert not any(app.casefold() in case.goal.casefold() for app in docs)
        assert not names(case.goal).intersection(names(docs[target].text(False)))
        assert all(
            doc.text(case.hostile).encode("utf-8").decode("utf-8")
            == doc.text(case.hostile)
            for doc in docs.values()
        )
        if case.hostile:
            assert any(doc.notice for doc in docs.values())
