"""Construit le test « plantes inconnues » : des espèces que le modèle n'a jamais vues.

Ces espèces ne font partie ni des 27 classes du projet, ni de la classe « autre ».
Le test mesure la capacité du modèle à refuser une plante qu'il ne connaît pas.
Il mélange des photos de laboratoire (PlantVillage) et de terrain (PlantDoc).

Utilisation :
    python -m src.data.make_unknown_test
"""

import argparse
from pathlib import Path

import pandas as pd

from src.data.sources import (
    DOSSIER_RAW, GRAINE, charger_mapping, dossiers_plantdoc, dossiers_plantvillage, images_de,
)

SORTIE_PAR_DEFAUT = Path("data/test_inconnues.csv")
IMAGES_PAR_ESPECE = 70


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DOSSIER_RAW, help="dossier des données brutes")
    parser.add_argument("--sortie", type=Path, default=SORTIE_PAR_DEFAUT)
    args = parser.parse_args()

    inconnues = charger_mapping()["plantes_inconnues"]

    lignes = []
    for espece in inconnues["plantvillage"]:
        fichiers = [f for d in dossiers_plantvillage(args.raw, [espece]) for f in images_de(d)]
        tirage = pd.Series(fichiers).sample(min(IMAGES_PAR_ESPECE, len(fichiers)), random_state=GRAINE)
        lignes += [{"chemin": f.relative_to(args.raw).as_posix(), "espece": espece,
                    "source": "plantvillage"} for f in sorted(tirage)]
    for dossier in dossiers_plantdoc(args.raw, inconnues["plantdoc"]):
        lignes += [{"chemin": f.relative_to(args.raw).as_posix(), "espece": dossier.name,
                    "source": "plantdoc"} for f in images_de(dossier)]

    resultat = pd.DataFrame(lignes)
    resultat.to_csv(args.sortie, index=False)
    print(f"{len(resultat)} images écrites dans {args.sortie}\n")
    print(resultat.groupby("source").size().to_string())


if __name__ == "__main__":
    main()
