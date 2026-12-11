"""Compte les photos PlantVillage (version couleur) pour les 6 plantes retenues.

Utilisation :
    python -m src.data.count_images
    python -m src.data.count_images --dossier "chemin/vers/color"
"""

import argparse
from pathlib import Path

DOSSIER_PAR_DEFAUT = Path("data/raw/plantvillage dataset/color")
EXTENSIONS_IMAGES = {".jpg", ".jpeg", ".png"}

# Préfixe des dossiers PlantVillage -> (nom affiché, nombre de photos attendu)
PLANTES = {
    "Tomato": ("Tomate", 18160),
    "Grape": ("Vigne", 4062),
    "Corn_(maize)": ("Maïs", 3852),
    "Apple": ("Pommier", 3171),
    "Pepper,_bell": ("Poivron", 2475),
    "Potato": ("Pomme de terre", 2152),
}


def compter_images(dossier_classe: Path) -> int:
    """Nombre de fichiers image dans un dossier de classe."""
    return sum(
        1 for f in dossier_classe.iterdir()
        if f.is_file() and f.suffix.lower() in EXTENSIONS_IMAGES
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dossier", type=Path, default=DOSSIER_PAR_DEFAUT,
                        help="dossier « color » de PlantVillage")
    args = parser.parse_args()

    if not args.dossier.is_dir():
        raise SystemExit(f"Dossier introuvable : {args.dossier}")

    total_classes = 0
    total_images = 0
    for prefixe, (nom, attendu) in PLANTES.items():
        classes = sorted(
            d for d in args.dossier.iterdir()
            if d.is_dir() and d.name.split("___")[0] == prefixe
        )
        print(f"\n{nom} ({len(classes)} classes)")
        total_plante = 0
        for classe in classes:
            n = compter_images(classe)
            total_plante += n
            maladie = classe.name.split("___")[1]
            print(f"  {maladie:<40} {n:>6}")
        statut = "OK" if total_plante == attendu else f"ÉCART (attendu : {attendu})"
        print(f"  {'Total':<40} {total_plante:>6}  {statut}")
        total_classes += len(classes)
        total_images += total_plante

    print(f"\nBilan : {total_classes} classes, {total_images} photos.")


if __name__ == "__main__":
    main()
