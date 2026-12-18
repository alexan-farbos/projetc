"""Surveillance du modèle en production : détection de dérive.

Lit le journal des prédictions (une ligne JSON par diagnostic), calcule
quelques indicateurs sur une période récente et les compare à la référence
mesurée sur le test terrain (src/monitoring/reference.json).

Une alerte est levée si :
- la confiance moyenne sur la plante baisse de plus de 10 points ;
- la part de réponses incertaines (plante non reconnue ou maladie incertaine)
  augmente de plus de 15 points ;
- la part de plantes non prises en charge augmente de plus de 15 points.

Lancement :
    python -m src.monitoring.drift_check --journal logs/predictions.jsonl
Le code de sortie vaut 1 en cas d'alerte, ce qui fait échouer un workflow CI.
"""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.data.count_images import PLANTES
from src.data.sources import CLASSE_AUTRE
from src.inference.decision import (MALADIE_INCERTAINE, NON_PRISE_EN_CHARGE,
                                    PLANTE_NON_RECONNUE, plante_de)

REFERENCE = Path(__file__).parent / "reference.json"

BAISSE_CONFIANCE_MAX = 0.10
HAUSSE_INCERTAINE_MAX = 0.15
HAUSSE_NON_PRISE_EN_CHARGE_MAX = 0.15
MINIMUM_PREDICTIONS = 30


def lire_journal(chemin: Path, jours: int | None = None) -> list[dict]:
    """Lignes du journal, limitées aux `jours` derniers jours si demandé."""
    lignes = [json.loads(ligne) for ligne in chemin.read_text(encoding="utf-8").splitlines() if ligne.strip()]
    if jours:
        limite = datetime.now(timezone.utc) - timedelta(days=jours)
        lignes = [ligne for ligne in lignes if datetime.fromisoformat(ligne["date"]) >= limite]
    return lignes


def nom_plante(classe: str) -> str:
    if classe == CLASSE_AUTRE:
        return "Autre"
    return PLANTES[plante_de(classe)][0]


def indicateurs(lignes: list[dict]) -> dict:
    """Indicateurs de santé du modèle sur un ensemble de prédictions."""
    n = len(lignes)
    if n == 0:
        return {"predictions": 0}
    statuts = Counter(ligne["statut"] for ligne in lignes)
    confiances = [ligne["confiance_plante"] for ligne in lignes if ligne["confiance_plante"] is not None]
    plantes = Counter(nom_plante(ligne["classe_probable"]) for ligne in lignes)
    return {
        "predictions": n,
        "confiance_moyenne": sum(confiances) / len(confiances) if confiances else None,
        "part_incertaine": (statuts[PLANTE_NON_RECONNUE] + statuts[MALADIE_INCERTAINE]) / n,
        "part_non_prise_en_charge": statuts[NON_PRISE_EN_CHARGE] / n,
        "statuts": {statut: nombre / n for statut, nombre in statuts.most_common()},
        "plantes": {plante: nombre / n for plante, nombre in plantes.most_common()},
    }


def alertes(actuels: dict, reference: dict) -> list[str]:
    """Écarts anormaux entre les indicateurs actuels et la référence."""
    messages = []
    if actuels["confiance_moyenne"] is not None:
        baisse = reference["confiance_moyenne"] - actuels["confiance_moyenne"]
        if baisse > BAISSE_CONFIANCE_MAX:
            messages.append(f"La confiance moyenne a baissé de {baisse * 100:.1f} points.")
    hausse = actuels["part_incertaine"] - reference["part_incertaine"]
    if hausse > HAUSSE_INCERTAINE_MAX:
        messages.append(f"La part de réponses incertaines a augmenté de {hausse * 100:.1f} points.")
    hausse = actuels["part_non_prise_en_charge"] - reference["part_non_prise_en_charge"]
    if hausse > HAUSSE_NON_PRISE_EN_CHARGE_MAX:
        messages.append(f"La part de plantes non prises en charge a augmenté de {hausse * 100:.1f} points.")
    return messages


def pourcent(valeur: float | None) -> str:
    return "-" if valeur is None else f"{valeur * 100:.1f} %"


def afficher(actuels: dict, reference: dict) -> None:
    print(f"Prédictions analysées : {actuels['predictions']}\n")
    print(f"{'Indicateur':<32}{'Actuel':>10}{'Référence':>12}")
    for cle, libelle in [("confiance_moyenne", "Confiance moyenne (plante)"),
                         ("part_incertaine", "Réponses incertaines"),
                         ("part_non_prise_en_charge", "Plantes non prises en charge")]:
        print(f"{libelle:<32}{pourcent(actuels[cle]):>10}{pourcent(reference[cle]):>12}")
    print("\nRépartition des plantes reconnues :")
    for plante, part in actuels["plantes"].items():
        print(f"  {plante:<18}{pourcent(part):>8}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Détecte une dérive du modèle à partir du journal.")
    parser.add_argument("--journal", type=Path, default=Path("logs/predictions.jsonl"))
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--jours", type=int, default=7, help="période analysée (0 = tout le journal)")
    args = parser.parse_args()

    reference = json.loads(args.reference.read_text(encoding="utf-8"))["indicateurs"]
    actuels = indicateurs(lire_journal(args.journal, args.jours))

    if actuels["predictions"] < MINIMUM_PREDICTIONS:
        print(f"Seulement {actuels['predictions']} prédiction(s) sur la période : "
              f"il en faut au moins {MINIMUM_PREDICTIONS} pour conclure.")
        return 0

    afficher(actuels, reference)
    messages = alertes(actuels, reference)
    if messages:
        print("\nALERTE : le modèle semble dériver.")
        for message in messages:
            print(f"  - {message}")
        return 1
    print("\nAucune dérive détectée.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
