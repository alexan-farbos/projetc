"""Chargement des images pour PyTorch à partir des listes CSV (splits, test terrain).

Utilisation (vérification rapide) :
    python -m src.training.dataset
"""

from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.data.sources import CLASSE_AUTRE, DOSSIER_RAW

SPLITS = Path("data/splits.csv")
TAILLE_IMAGE = 224
# Moyenne et écart-type d'ImageNet, sur lequel EfficientNet a été pré-entraîné
MOYENNE = (0.485, 0.456, 0.406)
ECART_TYPE = (0.229, 0.224, 0.225)


def lister_classes(splits: Path = SPLITS) -> list[str]:
    """Liste ordonnée des classes : les 27 classes triées, puis « autre » en dernier."""
    classes = sorted(set(pd.read_csv(splits)["classe"]) - {CLASSE_AUTRE})
    return classes + [CLASSE_AUTRE]


def transformations_entrainement() -> transforms.Compose:
    """Augmentations appliquées aux images d'entraînement uniquement.

    Recadrage, retournements, rotation, couleurs et flou varient la prise de vue
    pour rapprocher les photos de laboratoire de photos prises à la main.
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(TAILLE_IMAGE, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
        transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MOYENNE, ECART_TYPE),
    ])


def transformations_evaluation() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((TAILLE_IMAGE, TAILLE_IMAGE)),
        transforms.ToTensor(),
        transforms.Normalize(MOYENNE, ECART_TYPE),
    ])


class ImagesPlantes(Dataset):
    """Images listées dans un CSV (colonne « chemin », et « classe » si elle existe).

    csv : data/splits.csv, data/test_terrain.csv...
    split : « train », « val » ou « test » pour filtrer splits.csv ; None pour tout garder.
    racine : dossier auquel les chemins du CSV sont relatifs (data/raw en local,
             le dossier des données attachées sur Kaggle).
    """

    def __init__(self, csv: Path, classes: list[str], split: str | None = None,
                 racine: Path = DOSSIER_RAW, transform=None):
        table = pd.read_csv(csv)
        if split is not None:
            table = table[table["split"] == split]
        self.chemins = table["chemin"].tolist()
        self.classes = classes
        # Étiquette -1 pour une image sans classe connue (ex. test des plantes inconnues)
        index_classe = {nom: i for i, nom in enumerate(classes)}
        if "classe" in table:
            self.etiquettes = table["classe"].map(index_classe).fillna(-1).astype(int).tolist()
        else:
            self.etiquettes = [-1] * len(table)
        self.racine = Path(racine)
        self.transform = transform or transformations_evaluation()

    def __len__(self) -> int:
        return len(self.chemins)

    def __getitem__(self, i: int):
        # Conversion en RGB : quelques images ont un canal de transparence
        with Image.open(self.racine / self.chemins[i]) as image:
            image = image.convert("RGB")
        return self.transform(image), self.etiquettes[i]


if __name__ == "__main__":
    classes = lister_classes()
    print(f"{len(classes)} classes, « {classes[-1]} » en position {len(classes) - 1}\n")
    for split in ("train", "val", "test"):
        print(f"  {split:<6} {len(ImagesPlantes(SPLITS, classes, split)):>6} images")
    terrain = ImagesPlantes(Path("data/test_terrain.csv"), classes)
    print(f"  terrain {len(terrain):>5} images")
    image, etiquette = terrain[0]
    print(f"\nPremière image du test terrain : tenseur {tuple(image.shape)}, classe « {classes[etiquette]} »")
