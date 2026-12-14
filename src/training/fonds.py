"""Collage des feuilles PlantVillage sur des photos de fonds réalistes (jardin, pelouse, sous-bois...).

PlantVillage fournit, pour chaque photo, une version « segmentée » où le fond est noir :
elle sert de masque pour découper la feuille et la poser sur un autre fond.
"""

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from src.training.dataset import ImagesPlantes

SUFFIXE_SEGMENTE = "_final_masked.jpg"
SEUIL_FOND_NOIR = 20

# Scènes extérieures de Places365 utilisées comme fonds. Les vergers, vignes et champs de maïs
# sont exclus : ils montrent des plantes que le modèle doit lui-même reconnaître.
CATEGORIES_FONDS = [
    "/b/botanical_garden", "/f/field/cultivated", "/f/field/wild", "/f/forest/broadleaf",
    "/f/forest_path", "/f/formal_garden", "/l/lawn", "/p/park", "/p/pasture", "/p/patio",
    "/r/roof_garden", "/v/vegetable_garden", "/y/yard",
]


def telecharger_fonds(dossier: Path) -> list[Path]:
    """Télécharge la validation de Places365 (36 500 photos 256×256, environ 500 Mo)
    et renvoie les photos des catégories de CATEGORIES_FONDS (100 par catégorie)."""
    from torchvision.datasets import Places365

    places = Places365(dossier, split="val", small=True, download=True)
    gardees = {places.class_to_idx[nom] for nom in CATEGORIES_FONDS}
    return [Path(fichier) for fichier, cible in places.imgs if cible in gardees]


def chemin_segmente(chemin: str) -> Path:
    """« plantvillage dataset/color/Classe/x.JPG » -> « plantvillage dataset/segmented/Classe/x_final_masked.jpg »."""
    parties = list(Path(chemin).parts)
    parties[parties.index("color")] = "segmented"
    return Path(*parties[:-1]) / (Path(chemin).stem + SUFFIXE_SEGMENTE)


def masque_feuille(segmentee: Image.Image) -> Image.Image:
    """Masque de la feuille (blanc = feuille) : tout pixel qui n'est pas presque noir."""
    gris = np.asarray(segmentee.convert("L"))
    masque = Image.fromarray(np.where(gris > SEUIL_FOND_NOIR, 255, 0).astype(np.uint8))
    # Supprime les petits points isolés, puis adoucit le bord pour un collage moins visible
    return masque.filter(ImageFilter.MedianFilter(5)).filter(ImageFilter.GaussianBlur(1.5))


def fond_aleatoire(fonds: list[Path], taille: tuple[int, int]) -> Image.Image:
    """Morceau pris au hasard dans une photo de fond, à la taille demandée."""
    with Image.open(random.choice(fonds)) as fond:
        fond = fond.convert("RGB")
    largeur, hauteur = fond.size
    cote = int(min(largeur, hauteur) * random.uniform(0.5, 1.0))
    x, y = random.randint(0, largeur - cote), random.randint(0, hauteur - cote)
    return fond.crop((x, y, x + cote, y + cote)).resize(taille)


class ImagesSurFonds(ImagesPlantes):
    """Comme ImagesPlantes, mais une partie des feuilles est recollée sur un fond réaliste.

    fonds : photos de fonds disponibles.
    proportion : probabilité qu'une image soit recollée sur un fond (les autres restent intactes).
    """

    def __init__(self, *args, fonds: list[Path], proportion: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.fonds = list(fonds)
        self.proportion = proportion
        # Quelques photos n'ont pas de version segmentée : elles restent toujours intactes
        self.segmentees = [
            chemin_segmente(c) if (self.racine / chemin_segmente(c)).exists() else None
            for c in self.chemins
        ]

    def __getitem__(self, i: int):
        with Image.open(self.racine / self.chemins[i]) as image:
            image = image.convert("RGB")
        if self.segmentees[i] is not None and random.random() < self.proportion:
            with Image.open(self.racine / self.segmentees[i]) as segmentee:
                masque = masque_feuille(segmentee).resize(image.size)
            fond = fond_aleatoire(self.fonds, image.size)
            fond.paste(image, mask=masque)
            image = fond
        return self.transform(image), self.etiquettes[i]
