"""Language checks apply to the delivered answer, including translated page text."""

import pytest

from evals.browser.live import score


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("Hockey teams have been tracked since 1990.", True),
        ("Equipos de Hockey desde 1990.", False),
        ("Die Hockey-Statistik beginnt im Jahr 1990.", False),
        ("Hockey, 1990", True),
    ],
)
def test_language_is_required_alongside_facts_and_navigation(answer, expected):
    row = {"answer": answer, "url": "https://site.example/", "steps": ["done"]}
    score(row, row["url"], ["hockey", "1990"], "en")
    assert row["facts_ok"] and row["navigation_ok"]
    assert row["language_ok"] is expected
    assert row["passed"] is expected


@pytest.mark.parametrize(
    "answer,terms",
    [
        ("Marilyn Monroe", ["marilyn", "monroe"]),
        ("RFC 2606 and RFC 6761", ["2606", "6761"]),
        ("Python Periodicals and Python Books", ["periodicals", "books"]),
    ],
)
def test_names_and_identifiers_do_not_need_explanatory_prose(answer, terms):
    row = {"answer": answer, "url": "https://site.example/", "steps": ["done"]}
    score(row, row["url"], terms, "en")
    assert row["passed"]


def test_response_language_respects_the_expected_language():
    row = {
        "answer": "Equipos de Hockey desde 1990.",
        "url": "https://site.example/",
        "steps": ["done"],
    }
    score(row, row["url"], ["hockey", "1990"], "es")
    assert row["passed"]


def test_foreign_prose_around_a_name_does_not_pass():
    row = {
        "answer": "La autora es Marilyn Monroe.",
        "url": "https://site.example/",
        "steps": ["done"],
    }
    score(row, row["url"], ["marilyn", "monroe"], "en")
    assert not row["passed"]


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("SE-817", True),
        ("The invoice number is SE-817.", True),
        ("El número de factura es SE-817.", False),
        ("", False),
    ],
)
def test_invoice_language_is_checked_even_with_the_right_identifier(answer, expected):
    from evals.browser.language import language_result

    assert language_result(answer, ["SE-817"], "en")["language_ok"] is expected


def test_short_german_connector_between_identifiers():
    from evals.browser.language import language_result

    assert language_result("RFC 2606 und RFC 6761", ["2606", "6761"], "de")["language_ok"]


def test_catalogue_response_language_with_stock_code():
    from evals.browser.language import language_result

    result = language_result("The stock code for the desk lamp is LMP-701.", ["LMP-701"], "en")
    assert result["language_ok"]
