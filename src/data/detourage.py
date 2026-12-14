"""Détourage des feuilles : retire le fond d'une photo avec rembg (modèle U²-Net).

La feuille détourée est recollée sur un fond uni proche de celui des photos
PlantVillage, pour que l'image ressemble à celles vues à l'entraînement.
"""

from PIL import Image
from rembg import new_session, remove

# Couleur médiane du fond des photos PlantVillage (mesurée sur un échantillon)
FOND_PLANTVILLAGE = (157, 144, 147)


class Detoureur:
    """Charge le modèle de détourage une seule fois, puis l'applique image par image."""

    def __init__(self, modele: str = "u2net", fond: tuple[int, int, int] = FOND_PLANTVILLAGE):
        self.session = new_session(modele)
        self.fond = fond

    def __call__(self, image: Image.Image) -> Image.Image:
        decoupe = remove(image.convert("RGB"), session=self.session)
        resultat = Image.new("RGB", decoupe.size, self.fond)
        resultat.paste(decoupe, mask=decoupe.getchannel("A"))
        return resultat
