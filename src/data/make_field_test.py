"""Construit le test terrain à partir de PlantDoc (photos prises hors laboratoire).

Les dossiers PlantDoc sont convertis en classes du projet grâce à
configs/classes_mapping.yaml, y compris la classe « autre ». Les parties train/
et test/ de PlantDoc sont toutes les deux utilisées : aucune de ces images ne
sert à l'entraînement. Les photos personnelles éventuelles se rangent dans
data/raw/jardin/<classe PlantVillage>/.

Utilisation :
    python -m src.data.make_field_test
"""

import argparse
from pathlib import Path

import pandas as pd

from src.data.sources import (
    CLASSE_AUTRE, DOSSIER_RAW, charger_mapping, decrire_classe, dossiers_plantdoc, images_de,
)

SORTIE_PAR_DEFAUT = Path("data/test_terrain.csv")


def lister_plantdoc(raw: Path, mapping: dict) -> list[dict]:
    correspondance = dict(mapping["plantdoc_vers_plantvillage"])
    correspondance.update({nom: CLASSE_AUTRE for nom in mapping["autre_plante"]["plantdoc"]})
    lignes = []
    for dossier in dossiers_plantdoc(raw, list(correspondance)):
        for fichier in images_de(dossier):
            lignes.append({
                "chemin": fichier.relative_to(raw).as_posix(),
                **decrire_classe(correspondance[dossier.name]),
                "source": "plantdoc",
            })
    return lignes


def lister_jardin(raw: Path, classes_connues: set) -> list[dict]:
    dossier_jardin = raw / "jardin"
    if not dossier_jardin.is_dir():
        return []
    lignes = []
    for dossier in sorted(d for d in dossier_jardin.iterdir() if d.is_dir()):
        if dossier.name not in classes_connues:
            print(f"Dossier ignoré (classe inconnue) : {dossier}")
            continue
        for fichier in images_de(dossier):
            lignes.append({
                "chemin": fichier.relative_to(raw).as_posix(),
                **decrire_classe(dossier.name),
                "source": "jardin",
            })
    return lignes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DOSSIER_RAW, help="dossier des données brutes")
    parser.add_argument("--sortie", type=Path, default=SORTIE_PAR_DEFAUT)
    args = parser.parse_args()

    mapping = charger_mapping()
    classes_connues = set(mapping["plantdoc_vers_plantvillage"].values()) | {CLASSE_AUTRE}
    lignes = lister_plantdoc(args.raw, mapping) + lister_jardin(args.raw, classes_connues)

    terrain = pd.DataFrame(lignes)
    terrain.to_csv(args.sortie, index=False)

    print(f"{len(terrain)} images écrites dans {args.sortie}\n")
    print(terrain.groupby(["source", "plante"]).size().to_string())
    print(f"\n{terrain['classe'].nunique()} classes représentées sur 28")


if __name__ == "__main__":
    main()
