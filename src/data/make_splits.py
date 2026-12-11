"""Découpe PlantVillage (6 plantes, 27 classes) en entraînement, validation et test.

Le découpage est stratifié par classe et figé par une graine aléatoire.
Le résultat est écrit dans data/splits.csv, avec une ligne par image.

Utilisation :
    python -m src.data.make_splits
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.count_images import DOSSIER_PAR_DEFAUT, EXTENSIONS_IMAGES, PLANTES

SORTIE_PAR_DEFAUT = Path("data/splits.csv")
GRAINE = 42
PART_VALIDATION = 0.15
PART_TEST = 0.15


def lister_images(dossier: Path) -> pd.DataFrame:
    """Une ligne par image des 6 plantes, avec un chemin relatif au dossier « color »."""
    lignes = []
    for dossier_classe in sorted(dossier.iterdir()):
        if not dossier_classe.is_dir():
            continue
        prefixe, maladie = dossier_classe.name.split("___")
        if prefixe not in PLANTES:
            continue
        for fichier in sorted(dossier_classe.iterdir()):
            if fichier.is_file() and fichier.suffix.lower() in EXTENSIONS_IMAGES:
                lignes.append({
                    "chemin": fichier.relative_to(dossier).as_posix(),
                    "classe": dossier_classe.name,
                    "plante": PLANTES[prefixe][0],
                    "maladie": maladie,
                })
    return pd.DataFrame(lignes)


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
    parser.add_argument("--dossier", type=Path, default=DOSSIER_PAR_DEFAUT,
                        help="dossier « color » de PlantVillage")
    parser.add_argument("--sortie", type=Path, default=SORTIE_PAR_DEFAUT)
    args = parser.parse_args()

    images = lister_images(args.dossier)
    splits = decouper(images)
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(args.sortie, index=False)

    print(f"{len(splits)} images écrites dans {args.sortie}\n")
    resume = splits.groupby("split").size().reindex(["train", "val", "test"])
    for nom, n in resume.items():
        print(f"  {nom:<6} {n:>6}  ({n / len(splits):.1%})")
    plus_petite = splits.groupby(["classe", "split"]).size().unstack().min()
    print(f"\nPlus petite classe : {plus_petite['train']} / {plus_petite['val']} / {plus_petite['test']} images")


if __name__ == "__main__":
    main()
