"""Tests de la détection de dérive sur des journaux fabriqués à la main."""

import json
from datetime import datetime, timedelta, timezone

from src.monitoring.drift_check import alertes, indicateurs, lire_journal

REFERENCE = {"confiance_moyenne": 0.60, "part_incertaine": 0.50, "part_non_prise_en_charge": 0.15}


def ligne(statut="diagnostic", confiance=0.9, classe="Tomato___Late_blight", date=None):
    return {
        "date": (date or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "statut": statut,
        "classe_probable": classe,
        "confiance_plante": confiance,
    }


def test_indicateurs():
    lignes = [ligne(), ligne("plante_non_reconnue", 0.5), ligne("non_prise_en_charge", None, "autre"),
              ligne("maladie_incertaine", 0.7)]
    resultat = indicateurs(lignes)
    assert resultat["predictions"] == 4
    assert abs(resultat["confiance_moyenne"] - 0.7) < 1e-9
    assert resultat["part_incertaine"] == 0.5
    assert resultat["part_non_prise_en_charge"] == 0.25
    assert resultat["plantes"] == {"Tomate": 0.75, "Autre": 0.25}


def test_pas_d_alerte_si_proche_de_la_reference():
    lignes = [ligne(confiance=0.6)] * 5 + [ligne("plante_non_reconnue", 0.6)] * 5
    assert alertes(indicateurs(lignes), REFERENCE) == []


def test_alerte_si_la_confiance_baisse():
    lignes = [ligne(confiance=0.45)] * 5 + [ligne("plante_non_reconnue", 0.45)] * 5
    messages = alertes(indicateurs(lignes), REFERENCE)
    assert len(messages) == 1 and "confiance" in messages[0]


def test_alerte_si_les_plantes_inconnues_affluent():
    lignes = [ligne(confiance=0.6)] * 5 + [ligne("non_prise_en_charge", None, "autre")] * 5
    messages = alertes(indicateurs(lignes), REFERENCE)
    assert len(messages) == 1 and "non prises en charge" in messages[0]


def test_lire_journal_garde_les_derniers_jours(tmp_path):
    ancienne = ligne(date=datetime.now(timezone.utc) - timedelta(days=10))
    journal = tmp_path / "predictions.jsonl"
    journal.write_text("\n".join(json.dumps(l) for l in [ancienne, ligne(), ligne()]) + "\n", encoding="utf-8")
    assert len(lire_journal(journal)) == 3
    assert len(lire_journal(journal, jours=7)) == 2
