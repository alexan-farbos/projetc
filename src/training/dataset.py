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


def transformations_evaluation() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((TAILLE_IMAGE, TAILLE_IMAGE)),
        transforms.ToTensor(),
        transforms.Normalize(MOYENNE, ECART_TYPE),
    ])


class ImagesPlantes(Dataset):
    """Images listées dans un CSV (colonnes « chemin » et « classe »).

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
        index_classe = {nom: i for i, nom in enumerate(classes)}
        self.etiquettes = table["classe"].map(index_classe).tolist()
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
