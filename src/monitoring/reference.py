"""Calcule les indicateurs de référence de la surveillance du modèle.

La référence est le test terrain (photos prises hors laboratoire), plus
proche des photos envoyées par les utilisateurs que le jeu de validation.
On applique la règle de décision aux probabilités enregistrées par le
notebook 05, puis on calcule les mêmes indicateurs que sur le journal.

Lancement :
    python -m src.monitoring.reference
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.inference.decision import decide
from src.monitoring.drift_check import REFERENCE, indicateurs


def classes_du_modele(chemin_modele: Path) -> list[str]:
    session = ort.InferenceSession(str(chemin_modele), providers=["CPUExecutionProvider"])
    return json.loads(session.get_modelmeta().custom_metadata_map["classes"])


def arrondir(valeur, chiffres: int = 4):
    if isinstance(valeur, dict):
        return {cle: arrondir(v, chiffres) for cle, v in valeur.items()}
    return round(valeur, chiffres) if isinstance(valeur, float) else valeur


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probas", type=Path, default=Path("models/probas_fonds.npz"))
    parser.add_argument("--modele", type=Path, default=Path("models/effnet_b0_fonds.onnx"))
    parser.add_argument("--sortie", type=Path, default=REFERENCE)
    args = parser.parse_args()

    classes = classes_du_modele(args.modele)
    probas = np.load(args.probas)["terrain_probas"]
    lignes = []
    for vecteur in probas:
        reponse = decide(vecteur, classes)
        lignes.append({**reponse, "classe_probable": reponse["hypotheses"][0]["classe"]})

    reference = {"source": "test terrain (PlantDoc)", "modele": args.modele.name,
                 "indicateurs": arrondir(indicateurs(lignes))}
    args.sortie.write_text(json.dumps(reference, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Référence calculée sur {len(lignes)} photos du test terrain.")


if __name__ == "__main__":
    main()
