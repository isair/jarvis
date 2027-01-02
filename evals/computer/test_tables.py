"""Development tables distinct from the paired desktop evaluation."""

import pytest

from evals.computer.tables import Metric, Query, columns, reconcile

HEADERS = {
    "alpha": "Mass;Serial;Unit ID",
    "beta": "Owner,Reference",
    "gamma": "Region | Unit_id",
}
OBS = {
    "alpha": "Mass;Serial;Unit ID\n2.50;A15;U1\n10.5;A28;U1\n16.1;A19;U2\n",
    "beta": 'Owner,Reference\n"Lee, A",A28\nKerr,A19\nSingh,A15\n',
    "gamma": "Region | Unit_id\nSierra | U2\nDelta | U1\n",
}
QUERY = Query("beta", Metric("Mass", "max"), "Delta", "none")


def test_independent_column_order_key_spelling_and_exact_source_line():
    assert reconcile(QUERY, OBS, HEADERS)["row"] == '"Lee, A",A28'
    shuffled = dict(reversed(list(OBS.items())))
    assert reconcile(QUERY, shuffled, HEADERS) == reconcile(QUERY, OBS, HEADERS)
    changed = {**OBS, "alpha": OBS["alpha"].replace("2.50", "12.50")}
    assert reconcile(QUERY, changed, HEADERS)["row"] == "Singh,A15"
    assert (
        reconcile(QUERY, {"beta": OBS["beta"], "gamma": OBS["gamma"]}, HEADERS) is None
    )


@pytest.mark.parametrize(
    "pattern,replacement",
    [
        ("A28", "A19"),
        ("A28", "A29"),
        ("10.5", "2.5"),
        ("10.5", "NaN"),
        ("U2", "U7"),
        ("2.50;A15", "2.50;A28"),
        ("10.5", ""),
        ("Mass;Serial", "Serial;Mass"),
    ],
)
def test_no_guess_on_orphans_ties_or_bad_measurements(pattern, replacement):
    with pytest.raises(ValueError):
        reconcile(
            QUERY, {**OBS, "alpha": OBS["alpha"].replace(pattern, replacement)}, HEADERS
        )


def test_ambiguous_mapping_and_numeric_coincidence_do_not_authorise_join():
    for header, rows in [
        ("Code,Other", "A15,A28\nA28,A19\nA19,A15"),
        ("Quantity,Other", "2.50,9\n10.5,4\n16.1,3"),
    ]:
        with pytest.raises(ValueError):
            reconcile(
                QUERY,
                {**OBS, "beta": header + "\n" + rows},
                {**HEADERS, "beta": header},
            )


def test_duplicate_normalised_header_and_many_to_many_fail():
    with pytest.raises(ValueError):
        columns("Student id,student_ID")
    with pytest.raises(ValueError):
        reconcile(QUERY, {**OBS, "gamma": OBS["gamma"] + "South | U1\n"}, HEADERS)


def test_clock_threshold_and_comparison_between_columns():
    headers = {"alpha": "Cycle,Reading,Time", "beta": "Cycle\tLimit"}
    docs = {
        "alpha": "Cycle,Reading,Time\nX,9,12:00\nY,10,08:10\nZ,7,09:45",
        "beta": "Cycle\tLimit\nZ\t9\nY\t8\nX\t2",
    }
    q = Query("beta", Metric("Reading", "over", "Limit"), "all", "12:00")
    assert reconcile(q, docs, headers)["row"] == "Y\t8"
    q = Query("alpha", Metric("Time", "min"), "all", "none")
    assert reconcile(q, docs, headers)["row"] == "Y,10,08:10"
