"""Simule une dérive : envoie à l'API des photos de plantes qu'elle ne connaît pas.

Les photos sont tirées au hasard (graine fixe) parmi les plantes inconnues
de PlantDoc listées dans data/test_inconnues.csv (myrtillier, framboisier,
fraisier). Chaque appel à /predict ajoute une ligne au journal de l'API ;
drift_check.py doit ensuite lever une alerte.

Utilisation (l'API doit tourner) :
    python -m src.monitoring.simuler_derive --nombre 50
"""

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import requests

from src.data.sources import DOSSIER_RAW, GRAINE

INCONNUES = Path("data/test_inconnues.csv")


def choisir_photos(nombre: int, csv_inconnues: Path = INCONNUES) -> list[Path]:
    with csv_inconnues.open(encoding="utf-8") as fichier:
        lignes = [ligne for ligne in csv.DictReader(fichier) if ligne["source"] == "plantdoc"]
    return [DOSSIER_RAW / ligne["chemin"] for ligne in random.Random(GRAINE).sample(lignes, nombre)]


def envoyer(url: str, photos: list[Path]) -> Counter:
    statuts = Counter()
    with requests.Session() as session:
        for photo in photos:
            reponse = session.post(f"{url}/predict", files={"file": (photo.name, photo.read_bytes())})
            reponse.raise_for_status()
            statuts[reponse.json()["statut"]] += 1
    return statuts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--nombre", type=int, default=50)
    args = parser.parse_args()

    statuts = envoyer(args.url, choisir_photos(args.nombre))
    print(f"{args.nombre} photos de plantes inconnues envoyées à {args.url}/predict")
    for statut, nombre in statuts.most_common():
        print(f"  {statut:<22}{nombre:>4}")
