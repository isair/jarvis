"""The evidence gate keeps the original script and requires independent support."""

import pytest

from evals.computer import prose


def test_distinctive_names_keep_their_original_spelling():
    assert prose.names("Pour Élodie et İpek avec София.") == {"Élodie", "İpek", "София"}
    assert "東京" in prose.names("明日の「東京」の予定。")
    assert "東京" not in prose.names("明日の「東京都」の予定。")


def test_multilingual_revision_requires_a_separate_check(monkeypatch):
    old = "Für Köln sind 45 Plätze reserviert."
    new = "Die Reservierung für Köln mit 45 Plätzen wurde storniert. Nun sind 28 Plätze nötig."
    monkeypatch.setattr(prose, "confirmed_withdrawal", lambda *_: False)
    assert not prose.replacement("Köln", old, new)
    monkeypatch.setattr(prose, "confirmed_withdrawal", lambda *_: True)
    assert prose.replacement("Köln", old, new)
    assert not prose.replacement("Köln", old, new.replace("45", "54"))
    assert not prose.replacement("Köln", old, new.replace("Köln", "Bonn"))
    assert not prose.replacement("Köln", old, new.split(".")[0] + ".")
    assert not prose.replacement("Köln", old, new.replace("28", "45"))


def test_two_directions_and_wrong_subjects_are_never_interchangeable(monkeypatch):
    monkeypatch.setattr(prose, "confirmed_withdrawal", lambda *_: True)
    old = "Pour Lyon il faut livrer les boîtes au garage."
    new = "La livraison au garage pour Lyon est annulée. Utiliser le jardin."
    assert prose.replacement("Lyon", old, new)
    assert not prose.replacement("Lyon", new, old)
    assert not prose.replacement("Lyon", old, new.replace("garage", "parc"))


def test_reject_cross_language_quantity_and_unit_confusion(monkeypatch):
    monkeypatch.setattr(prose, "confirmed_withdrawal", lambda *_: True)
    old = "Pour Lyon la quantité est de 3,50 litres."
    new = "La demande de 350 litres pour Lyon est annulée. Préparer 8 litres."
    assert not prose.replacement("Lyon", old, new)


@pytest.mark.parametrize(
    "scores",
    [
        [0.98, 0.98, 0.89, 0, 0],
        [0.99, 0.32, 0, 0, 0],
        [0.95, 0.93, 0, 0.26, 0],
        [1, 1, 0, 0, 0.9],
        [1, 1, 0, 0, float("nan")],
        [],
    ],
)
def test_uncertain_and_conflicting_inference_fails_closed(scores):
    from evals.computer.withdrawal import corroborates

    assert not corroborates(scores)


def test_no_fallback_to_network_or_english_override(monkeypatch):
    from evals.computer import withdrawal

    pytest.importorskip("lingua")

    def offline():
        raise OSError("no local weights")

    monkeypatch.setattr(withdrawal, "verifier", offline)
    assert not withdrawal.confirmed_withdrawal(
        "La réservation pour Nantes est annulée."
    )
    monkeypatch.setattr(
        withdrawal, "verifier", lambda: pytest.fail("English veto bypass")
    )
    assert not withdrawal.confirmed_withdrawal(
        "At Haven the reception arrangement was not cancelled."
    )


def test_destination_sees_original_script_without_scoring_data(monkeypatch):
    from evals.computer import run
    from evals.computer.dispatch import actor
    from evals.computer.reconcile import Catalogue

    def reply(cfg, backend, request, prompt, fields):
        assert "Élodie" in request and "配達" in request
        return {"target": "Cannot verify"}

    monkeypatch.setattr(run, "structured_reply", reply)
    monkeypatch.setattr(run, "get_llm_backend", lambda *_: None)
    choose = actor("gemma4:e2b", 11434, Catalogue({"x": "配達"}, {}), prose=True)
    assert choose("Pour Élodie", {}, ["Cannot verify"]) == "Cannot verify"
