"""Diagnostic d'une photo avec le modèle ONNX, sans PyTorch.

Le prétraitement reproduit celui de l'évaluation (src/training/dataset.py) :
redimensionnement en 224×224, valeurs entre 0 et 1, normalisation ImageNet.
"""

import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

from src.inference.decision import decide

TAILLE_IMAGE = 224
MOYENNE = np.array([0.485, 0.456, 0.406], dtype=np.float32)
ECART_TYPE = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ImageIllisible(ValueError):
    """Le fichier envoyé n'est pas une image que l'on sait ouvrir."""


def lire_image(contenu: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(contenu))
        # Les photos de téléphone indiquent leur sens dans les données EXIF
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as erreur:
        raise ImageIllisible("Le fichier n'est pas une image JPG ou PNG lisible.") from erreur


def preparer(image: Image.Image) -> np.ndarray:
    """Image PIL -> tableau (1, 3, 224, 224) prêt pour le modèle."""
    image = image.resize((TAILLE_IMAGE, TAILLE_IMAGE), Image.BILINEAR)
    tableau = np.asarray(image, dtype=np.float32) / 255.0
    tableau = (tableau - MOYENNE) / ECART_TYPE
    return tableau.transpose(2, 0, 1)[np.newaxis]


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


class Diagnostiqueur:
    """Charge le modèle une seule fois, puis diagnostique autant de photos que voulu."""

    def __init__(self, chemin_modele: Path):
        self.session = ort.InferenceSession(str(chemin_modele), providers=["CPUExecutionProvider"])
        metadonnees = self.session.get_modelmeta().custom_metadata_map
        self.classes: list[str] = json.loads(metadonnees["classes"])

    def probabilites(self, image: Image.Image) -> np.ndarray:
        logits = self.session.run(None, {"image": preparer(image)})[0][0]
        return softmax(logits)

    def diagnostiquer(self, contenu: bytes) -> dict:
        """Octets d'une photo -> réponse de la règle de décision."""
        return decide(self.probabilites(lire_image(contenu)), self.classes)
