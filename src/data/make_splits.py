"""Découpe les données d'entraînement en entraînement, validation et test.

Contenu : les 27 classes PlantVillage des 6 plantes du projet, plus une classe
« autre » tirée d'espèces PlantVillage hors projet (configs/classes_mapping.yaml).
Le découpage est stratifié par classe et figé par une graine aléatoire.
Le résultat est écrit dans data/splits.csv, avec une ligne par image.

Utilisation :
    python -m src.data.make_splits
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.count_images import PLANTES
from src.data.sources import (
    CLASSE_AUTRE, DOSSIER_RAW, GRAINE, charger_mapping, decrire_classe,
    dossiers_plantvillage, images_de,
)

SORTIE_PAR_DEFAUT = Path("data/splits.csv")
PART_VALIDATION = 0.15
PART_TEST = 0.15
TAILLE_AUTRE = 3000


def lister_plantes_du_projet(raw: Path) -> pd.DataFrame:
    lignes = []
    for dossier in dossiers_plantvillage(raw, list(PLANTES)):
        for fichier in images_de(dossier):
            lignes.append({"chemin": fichier.relative_to(raw).as_posix(),
                           **decrire_classe(dossier.name)})
    return pd.DataFrame(lignes)


def echantillonner_autre(raw: Path, especes: list[str], taille: int = TAILLE_AUTRE) -> pd.DataFrame:
    """Tire le même nombre d'images dans chaque espèce hors projet."""
    par_espece = taille // len(especes)
    morceaux = []
    for espece in especes:
        fichiers = [f for d in dossiers_plantvillage(raw, [espece]) for f in images_de(d)]
        tirage = pd.Series(fichiers).sample(min(par_espece, len(fichiers)), random_state=GRAINE)
        morceaux.append(pd.DataFrame({"chemin": [f.relative_to(raw).as_posix() for f in tirage]}))
    autre = pd.concat(morceaux, ignore_index=True)
    for colonne, valeur in decrire_classe(CLASSE_AUTRE).items():
        autre[colonne] = valeur
    return autre


def decouper(images: pd.DataFrame, graine: int = GRAINE) -> pd.DataFrame:
    """Ajoute une colonne « split » : train (70 %), val (15 %) ou test (15 %)."""
    train, reste = train_test_split(
        images, test_size=PART_VALIDATION + PART_TEST,
        stratify=images["classe"], random_state=graine,
    )
    val, test = train_test_split(
        reste, test_size=PART_TEST / (PART_VALIDATION + PART_TEST),
        stratify=reste["classe"], random_state=graine,
    )
    resultat = pd.concat([
        train.assign(split="train"),
        val.assign(split="val"),
        test.assign(split="test"),
    ])
    return resultat.sort_values(["classe", "chemin"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DOSSIER_RAW, help="dossier des données brutes")
    parser.add_argument("--sortie", type=Path, default=SORTIE_PAR_DEFAUT)
    args = parser.parse_args()

    especes_autre = charger_mapping()["autre_plante"]["plantvillage"]
    images = pd.concat([
        lister_plantes_du_projet(args.raw),
        echantillonner_autre(args.raw, especes_autre),
    ], ignore_index=True)
    splits = decouper(images)
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(args.sortie, index=False)

    print(f"{len(splits)} images écrites dans {args.sortie} ({splits['classe'].nunique()} classes)\n")
    resume = splits.groupby("split").size().reindex(["train", "val", "test"])
    for nom, n in resume.items():
        print(f"  {nom:<6} {n:>6}  ({n / len(splits):.1%})")
    autre = splits[splits["classe"] == CLASSE_AUTRE].groupby("split").size()
    print(f"\nClasse « autre » : {autre['train']} / {autre['val']} / {autre['test']} images")


if __name__ == "__main__":
    main()
