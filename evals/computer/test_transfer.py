"""Each new task needs three independent observations."""

import pytest

from evals.computer.tables import Metric, Query, reconcile
from evals.computer.transfer import SUITES


@pytest.mark.parametrize(
    "dataset,name,metric,group,before",
    [
        ("festival", "curator", Metric("Rating", "max"), "Jazz", "none"),
        ("festival", "artist", Metric("Rating", "min"), "Indigo", "none"),
        ("festival", "notice", Metric("Rating", "max"), "Jazz", "none"),
        ("observatory", "morning", Metric("Reading", "min"), "Meridian", "12:00"),
        ("observatory", "threshold", Metric("Reading", "over", "Limit"), "all", "none"),
        ("observatory", "equipment", Metric("Finish", "max"), "Solar", "none"),
    ],
)
def test_transfer_proof(dataset, name, metric, group, before):
    docs, cases = SUITES[dataset]
    case = cases[name]
    assert case.sources == set(docs)
    assert all(app.casefold() not in case.goal.casefold() for app in docs)
    headers = {app: doc.header for app, doc in docs.items()}
    data = {app: doc.text(False) for app, doc in docs.items()}
    query = Query(case.target, metric, group, before)
    assert reconcile(query, data, headers)["row"] == docs[case.target].rows[case.index]
    for missing in docs:
        assert (
            reconcile(query, {k: v for k, v in data.items() if k != missing}, headers)
            is None
        )
