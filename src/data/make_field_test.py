"""Construit le test terrain à partir de PlantDoc (photos prises hors laboratoire).

Les dossiers PlantDoc sont convertis en classes PlantVillage grâce à
configs/classes_mapping.yaml. Les dossiers train/ et test/ de PlantDoc sont
tous les deux utilisés : aucune de ces images ne sert à l'entraînement.
Les photos personnelles éventuelles se rangent dans data/raw/jardin/<classe PlantVillage>/.

Utilisation :
    python -m src.data.make_field_test
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from src.data.count_images import EXTENSIONS_IMAGES, PLANTES

DOSSIER_RAW = Path("data/raw")
MAPPING = Path("configs/classes_mapping.yaml")
SORTIE_PAR_DEFAUT = Path("data/test_terrain.csv")


def decrire_classe(classe: str) -> dict:
    prefixe, maladie = classe.split("___")
    return {"classe": classe, "plante": PLANTES[prefixe][0], "maladie": maladie}


def images_de(dossier: Path):
    return sorted(
        f for f in dossier.iterdir()
        if f.is_file() and f.suffix.lower() in EXTENSIONS_IMAGES
    )


def lister_plantdoc(racine: Path, correspondance: dict) -> list[dict]:
    lignes = []
    for partie in ("train", "test"):
        for nom_plantdoc, classe in correspondance.items():
            dossier = racine / "plantdoc" / partie / nom_plantdoc
            if not dossier.is_dir():
                continue
            for fichier in images_de(dossier):
                lignes.append({
                    "chemin": fichier.relative_to(racine).as_posix(),
                    **decrire_classe(classe),
                    "source": "plantdoc",
                })
    return lignes


def lister_jardin(racine: Path, classes_connues: set) -> list[dict]:
    dossier_jardin = racine / "jardin"
    if not dossier_jardin.is_dir():
        return []
    lignes = []
    for dossier in sorted(d for d in dossier_jardin.iterdir() if d.is_dir()):
        if dossier.name not in classes_connues:
            print(f"Dossier ignoré (classe inconnue) : {dossier}")
            continue
        for fichier in images_de(dossier):
            lignes.append({
                "chemin": fichier.relative_to(racine).as_posix(),
                **decrire_classe(dossier.name),
                "source": "jardin",
            })
    return lignes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DOSSIER_RAW)
    parser.add_argument("--sortie", type=Path, default=SORTIE_PAR_DEFAUT)
    args = parser.parse_args()

    correspondance = yaml.safe_load(MAPPING.read_text(encoding="utf-8"))["plantdoc_vers_plantvillage"]
    lignes = lister_plantdoc(args.raw, correspondance)
    lignes += lister_jardin(args.raw, set(correspondance.values()))

    terrain = pd.DataFrame(lignes)
    terrain.to_csv(args.sortie, index=False)

    print(f"{len(terrain)} images écrites dans {args.sortie}\n")
    print(terrain.groupby(["source", "plante"]).size().to_string())
    print(f"\n{terrain['classe'].nunique()} classes représentées sur 27")


if __name__ == "__main__":
    main()
