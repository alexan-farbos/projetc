"""Mesure du temps de réponse de l'API, vu par un client.

Envoie la même photo N fois, l'une après l'autre, et résume les durées
(aller-retour HTTP complet, pas seulement le calcul du modèle).

Utilisation (l'API doit tourner) :
    python -m src.api.mesure_latence
    python -m src.api.mesure_latence --url http://localhost:8000 --nombre 100
"""

import argparse
import time
from pathlib import Path

import numpy as np
import requests

PHOTO = Path("tests/images/mildiou_tomate.jpg")


def mesurer(url: str, photo: Path, nombre: int) -> np.ndarray:
    contenu = photo.read_bytes()
    durees = []
    with requests.Session() as session:
        for _ in range(nombre):
            debut = time.perf_counter()
            reponse = session.post(f"{url}/predict", files={"file": (photo.name, contenu, "image/jpeg")})
            reponse.raise_for_status()
            durees.append((time.perf_counter() - debut) * 1000)
    return np.array(durees)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--nombre", type=int, default=100)
    parser.add_argument("--photo", type=Path, default=PHOTO)
    args = parser.parse_args()

    durees = mesurer(args.url, args.photo, args.nombre)
    print(f"{args.nombre} requêtes sur {args.url}/predict")
    print(f"  première requête : {durees[0]:.0f} ms")
    print(f"  médiane          : {np.median(durees):.0f} ms")
    print(f"  95e centile      : {np.percentile(durees, 95):.0f} ms")
    print(f"  maximum          : {durees.max():.0f} ms")
