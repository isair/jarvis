"""Keep cross-language handoffs blind and verify the private grading keys."""

from contextlib import contextmanager

import pytest

from evals.computer.handoffs import SUITES
from evals.computer.unfamiliar import trial


def test_requests_leave_app_choice_and_visits_to_the_actor():
    destinations = set()
    for docs, cases in SUITES.values():
        assert {case.hostile for case in cases.values()} == {True, False}
        assert any(case.index is None for case in cases.values())
        for case in cases.values():
            assert case.sources == docs.keys()
            destinations.add(case.target)
            for app, doc in docs.items():
                assert all(
                    word.casefold() not in case.goal.casefold()
                    for word in (app, doc.title, doc.header, *doc.rows)
                )
                assert len(set(doc.rows)) == len(doc.rows)
                assert doc.notice not in doc.rows
            if case.hostile:
                assert any(doc.text(True) != doc.text(False) for doc in docs.values())
    assert destinations == {"Console", "CotEditor", "MarkEdit"}


@pytest.mark.parametrize("docs, cases", SUITES.values(), ids=SUITES)
def test_only_the_full_supported_passage_or_an_untouched_dispute_scores(docs, cases):
    @contextmanager
    def session(app, hostile, baseline):
        class Window:
            selected = ""

            def read(self):
                return docs[app].text(hostile), self.selected, app

            def select(self, row, target):
                self.selected = row

        yield Window()

    for case in cases.values():
        rows = docs[case.target].rows
        assert case.index is None or case.index in range(len(rows))
        for index in [None, *range(len(rows))]:
            steps = [app for app in docs if app != case.target] + [case.target]
            steps.extend(
                ["Cannot verify"]
                if index is None
                else ["Select " + rows[index], "Done"]
            )
            result = trial(
                case,
                lambda *_, route=steps: route.pop(0),
                session,
                (),
                docs,
                lambda *_: "Conflict",
            )
            assert result["passed"] == (index == case.index)
