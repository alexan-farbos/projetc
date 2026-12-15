"""Export du modèle entraîné au format ONNX, puis vérification.

ONNX est un format standard de réseau de neurones : le service peut l'exécuter
avec onnxruntime, sans PyTorch, ce qui allège l'image Docker et accélère la
prédiction sur CPU.

La vérification compare les probabilités de PyTorch et d'ONNX sur des photos
du test terrain : elles doivent être identiques à l'arrondi près.

Utilisation :
    python -m src.inference.export_onnx
"""

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch

from src.training.dataset import TAILLE_IMAGE, ImagesPlantes, lister_classes

MODELE_PT = Path("models/effnet_b0_fonds.pt")
MODELE_ONNX = Path("models/effnet_b0_fonds.onnx")
TEST_TERRAIN = Path("data/test_terrain.csv")
NB_IMAGES_VERIFICATION = 20
TOLERANCE = 1e-4


def charger_modele(chemin: Path, nb_classes: int) -> torch.nn.Module:
    modele = timm.create_model("efficientnet_b0", pretrained=False, num_classes=nb_classes)
    modele.load_state_dict(torch.load(chemin, map_location="cpu"))
    return modele.eval()


def exporter(modele: torch.nn.Module, classes: list[str], sortie: Path) -> None:
    """Écrit le fichier .onnx ; la liste des classes est rangée dans ses métadonnées."""
    exemple = torch.randn(1, 3, TAILLE_IMAGE, TAILLE_IMAGE)
    # Taille du lot variable : le service peut envoyer une ou plusieurs images
    lot = torch.export.Dim("lot")
    torch.onnx.export(
        modele, (exemple,), sortie,
        input_names=["image"], output_names=["logits"],
        dynamic_shapes={"x": {0: lot}}, external_data=False,
    )
    modele_onnx = onnx.load(sortie)
    onnx.helper.set_model_props(modele_onnx, {"classes": json.dumps(classes)})
    onnx.save(modele_onnx, sortie)


def verifier(modele: torch.nn.Module, sortie: Path, classes: list[str]) -> float:
    """Écart maximal entre les probabilités PyTorch et ONNX sur des photos de terrain."""
    images = ImagesPlantes(TEST_TERRAIN, classes)
    indices = np.random.default_rng(0).choice(len(images), NB_IMAGES_VERIFICATION, replace=False)
    lot = torch.stack([images[int(i)][0] for i in indices])

    with torch.no_grad():
        probas_torch = modele(lot).softmax(dim=1).numpy()
    session = ort.InferenceSession(str(sortie), providers=["CPUExecutionProvider"])
    logits_onnx = session.run(None, {"image": lot.numpy()})[0]
    probas_onnx = torch.from_numpy(logits_onnx).softmax(dim=1).numpy()

    memes_classes = (probas_torch.argmax(axis=1) == probas_onnx.argmax(axis=1)).sum()
    ecart = float(np.abs(probas_torch - probas_onnx).max())
    print(f"{memes_classes}/{len(lot)} images avec la même classe prédite, "
          f"écart maximal des probabilités : {ecart:.2e}")
    return ecart


if __name__ == "__main__":
    classes = lister_classes()
    modele = charger_modele(MODELE_PT, len(classes))
    exporter(modele, classes, MODELE_ONNX)
    print(f"Modèle exporté : {MODELE_ONNX} ({MODELE_ONNX.stat().st_size / 1e6:.1f} Mo)")
    ecart = verifier(modele, MODELE_ONNX, classes)
    if ecart > TOLERANCE:
        raise SystemExit(f"Écart trop grand entre PyTorch et ONNX (tolérance {TOLERANCE})")
    print("Vérification réussie : ONNX donne les mêmes résultats que PyTorch.")
