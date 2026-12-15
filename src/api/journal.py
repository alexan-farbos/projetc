"""Journal des prédictions : une ligne JSON par appel, sans la photo.

Il sert à surveiller le modèle en production (répartition des réponses,
baisse de la confiance au fil du temps).
"""

import json
from datetime import datetime, timezone
from pathlib import Path


class Journal:
    def __init__(self, chemin: Path):
        self.chemin = Path(chemin)
        self.chemin.parent.mkdir(parents=True, exist_ok=True)

    def ecrire(self, reponse: dict) -> None:
        ligne = {
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "statut": reponse["statut"],
            "classe": reponse["classe"],
            "classe_probable": reponse["hypotheses"][0]["classe"],
            "confiance_plante": reponse["confiance_plante"],
            "confiance_maladie": reponse["confiance_maladie"],
            "temps_ms": reponse["temps_ms"],
        }
        with self.chemin.open("a", encoding="utf-8") as fichier:
            fichier.write(json.dumps(ligne, ensure_ascii=False) + "\n")
