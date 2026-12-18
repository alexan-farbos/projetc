"""API du service de diagnostic.

Lancement en local :
    uvicorn src.api.main:app --reload
puis documentation interactive sur http://localhost:8000/docs
"""

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile

from src.api.inference import Diagnostiqueur, ImageIllisible
from src.api.journal import Journal
from src.data.count_images import PLANTES
from src.data.sources import CLASSE_AUTRE
from src.inference.decision import plante_de

MODELE = Path(os.environ.get("PROJETC_MODELE", "models/effnet_b0_fonds.onnx"))
JOURNAL = Path(os.environ.get("PROJETC_JOURNAL", "logs/predictions.jsonl"))
CONSEILS = Path(__file__).parent / "conseils.json"

etat = {}


@asynccontextmanager
async def cycle_de_vie(app: FastAPI):
    # Chargé une seule fois au démarrage, puis partagé par toutes les requêtes
    etat["diagnostiqueur"] = Diagnostiqueur(MODELE)
    etat["conseils"] = json.loads(CONSEILS.read_text(encoding="utf-8"))
    etat["journal"] = Journal(JOURNAL)
    yield
    etat.clear()


app = FastAPI(
    title="Tomato Vision",
    description="Diagnostic des maladies des plantes à partir d'une photo de feuille.",
    version="0.1.0",
    lifespan=cycle_de_vie,
)


def nommer(classe: str) -> str:
    """« Tomato___Late_blight » -> « Tomate : Mildiou »."""
    if classe == CLASSE_AUTRE:
        return "Autre plante (non prise en charge)"
    plante = PLANTES[plante_de(classe)][0]
    return f"{plante} : {etat['conseils']['maladies'][classe]['nom']}"


@app.get("/health")
def health() -> dict:
    """Indique que le service est démarré et que le modèle est chargé."""
    return {"statut": "ok", "modele": MODELE.name}


@app.get("/classes")
def classes() -> dict:
    """Plantes prises en charge et classes que le modèle sait reconnaître."""
    connues = [c for c in etat["diagnostiqueur"].classes if c != CLASSE_AUTRE]
    return {"plantes": [nom for nom, _ in PLANTES.values()], "classes": connues}


@app.post("/predict")
async def predict(file: UploadFile) -> dict:
    """Diagnostique la photo d'une feuille, sans avoir à préciser la plante."""
    debut = time.perf_counter()
    try:
        reponse = etat["diagnostiqueur"].diagnostiquer(await file.read())
    except ImageIllisible as erreur:
        raise HTTPException(status_code=400, detail=str(erreur))
    for hypothese in reponse["hypotheses"]:
        hypothese["nom"] = nommer(hypothese["classe"])
    if reponse["classe"] is not None:
        fiche = etat["conseils"]["maladies"][reponse["classe"]]
        reponse["maladie"] = fiche["nom"]
        reponse["conseil"] = {**fiche, "avertissement": etat["conseils"]["avertissement"]}
    reponse["temps_ms"] = round((time.perf_counter() - debut) * 1000, 1)
    etat["journal"].ecrire(reponse)
    return reponse
