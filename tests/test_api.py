"""Tests de l'API : routes, réponses du modèle sur des photos connues, erreurs.

Ces tests ont besoin du modèle ONNX (models/effnet_b0_fonds.onnx) ; ils sont
ignorés s'il est absent.
"""

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api import main
from src.inference.decision import DIAGNOSTIC, NON_PRISE_EN_CHARGE, PLANTE_NON_RECONNUE

IMAGES = Path(__file__).parent / "images"

pytestmark = pytest.mark.skipif(not main.MODELE.exists(), reason=f"modèle absent : {main.MODELE}")


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Journal écrit dans un dossier temporaire pour ne pas remplir logs/
    monkeypatch.setattr(main, "JOURNAL", tmp_path / "predictions.jsonl")
    with TestClient(main.app) as client:
        yield client


def envoyer(client: TestClient, contenu: bytes, nom: str = "photo.jpg"):
    return client.post("/predict", files={"file": (nom, contenu, "image/jpeg")})


def test_health(client):
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json()["statut"] == "ok"


def test_classes(client):
    contenu = client.get("/classes").json()
    assert len(contenu["plantes"]) == 6
    assert len(contenu["classes"]) == 27


def test_chaque_classe_a_une_fiche_conseil(client):
    classes = client.get("/classes").json()["classes"]
    fiches = json.loads(main.CONSEILS.read_text(encoding="utf-8"))["maladies"]
    assert set(classes) == set(fiches)


def test_photo_connue_de_mildiou(client):
    reponse = envoyer(client, (IMAGES / "mildiou_tomate.jpg").read_bytes())
    assert reponse.status_code == 200
    contenu = reponse.json()
    assert contenu["statut"] == DIAGNOSTIC
    assert contenu["classe"] == "Tomato___Late_blight"
    assert contenu["maladie"] == "Mildiou"
    assert "traitement" in contenu["conseil"]
    assert contenu["hypotheses"][0]["nom"] == "Tomate : Mildiou"


def test_plante_non_prise_en_charge(client):
    contenu = envoyer(client, (IMAGES / "oranger.jpg").read_bytes()).json()
    assert contenu["statut"] == NON_PRISE_EN_CHARGE
    assert contenu["plante"] is None


def test_image_sans_feuille(client):
    # Image unie couleur ciel : aucune plante ne doit être reconnue
    tampon = io.BytesIO()
    Image.new("RGB", (400, 300), (135, 190, 235)).save(tampon, format="PNG")
    contenu = envoyer(client, tampon.getvalue(), "ciel.png").json()
    assert contenu["statut"] == PLANTE_NON_RECONNUE


def test_fichier_qui_n_est_pas_une_image(client):
    reponse = envoyer(client, b"ceci n'est pas une photo", "notes.txt")
    assert reponse.status_code == 400
    assert "image" in reponse.json()["detail"]


def test_journal_une_ligne_par_prediction(client):
    envoyer(client, (IMAGES / "mildiou_tomate.jpg").read_bytes())
    envoyer(client, (IMAGES / "oranger.jpg").read_bytes())
    lignes = main.JOURNAL.read_text(encoding="utf-8").splitlines()
    assert len(lignes) == 2
    assert json.loads(lignes[0])["classe"] == "Tomato___Late_blight"
