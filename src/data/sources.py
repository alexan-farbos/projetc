"""Chemins et outils communs aux scripts de préparation des données."""

from pathlib import Path

import yaml

from src.data.count_images import EXTENSIONS_IMAGES, PLANTES

DOSSIER_RAW = Path("data/raw")
SOUS_DOSSIER_PLANTVILLAGE = Path("plantvillage dataset/color")
SOUS_DOSSIER_PLANTDOC = Path("plantdoc")
MAPPING = Path("configs/classes_mapping.yaml")

CLASSE_AUTRE = "autre"
GRAINE = 42


def charger_mapping(chemin: Path = MAPPING) -> dict:
    return yaml.safe_load(chemin.read_text(encoding="utf-8"))


def images_de(dossier: Path) -> list[Path]:
    """Fichiers image d'un dossier, triés pour un résultat reproductible."""
    return sorted(
        f for f in dossier.iterdir()
        if f.is_file() and f.suffix.lower() in EXTENSIONS_IMAGES
    )


def decrire_classe(classe: str) -> dict:
    """Colonnes classe / plante / maladie à partir d'un nom de classe."""
    if classe == CLASSE_AUTRE:
        return {"classe": CLASSE_AUTRE, "plante": "Autre", "maladie": ""}
    prefixe, maladie = classe.split("___")
    return {"classe": classe, "plante": PLANTES[prefixe][0], "maladie": maladie}


def dossiers_plantvillage(raw: Path, especes: list[str]) -> list[Path]:
    """Dossiers de classe PlantVillage appartenant aux espèces données (préfixes)."""
    racine = raw / SOUS_DOSSIER_PLANTVILLAGE
    return sorted(
        d for d in racine.iterdir()
        if d.is_dir() and d.name.split("___")[0] in especes
    )


def dossiers_plantdoc(raw: Path, noms: list[str]) -> list[Path]:
    """Dossiers PlantDoc (parties train et test) portant les noms donnés."""
    racine = raw / SOUS_DOSSIER_PLANTDOC
    return [
        racine / partie / nom
        for partie in ("train", "test")
        for nom in noms
        if (racine / partie / nom).is_dir()
    ]
