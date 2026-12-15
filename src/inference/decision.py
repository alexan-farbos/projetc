"""Règle de décision : transforme les probabilités du modèle en réponse honnête.

Trois verrous successifs :
1. la classe la plus probable est « autre »           -> plante non prise en charge ;
2. la plante la plus probable a une confiance trop basse -> plante non reconnue ;
3. le modèle hésite entre les maladies de cette plante  -> maladie incertaine ;
sinon le diagnostic complet est donné.

La confiance d'une plante est la somme des probabilités de ses classes
(ex. Tomate = somme des 10 classes « Tomato___… »).
"""

import numpy as np

from src.data.count_images import PLANTES
from src.data.sources import CLASSE_AUTRE

SEUIL_PLANTE = 0.70
SEUIL_MALADIE = 0.60

NON_PRISE_EN_CHARGE = "non_prise_en_charge"
PLANTE_NON_RECONNUE = "plante_non_reconnue"
MALADIE_INCERTAINE = "maladie_incertaine"
DIAGNOSTIC = "diagnostic"


def plante_de(classe: str) -> str:
    """« Tomato___Late_blight » -> « Tomato »."""
    return classe.split("___")[0]


def decide(probas: np.ndarray, classes: list[str],
           seuil_plante: float = SEUIL_PLANTE, seuil_maladie: float = SEUIL_MALADIE) -> dict:
    """Réponse du service pour une image, à partir de ses probabilités (une par classe)."""
    probas = np.asarray(probas, dtype=float)
    meilleures = np.argsort(probas)[::-1][:3]
    reponse = {
        "statut": None,
        "plante": None,
        "classe": None,
        "confiance_plante": None,
        "confiance_maladie": None,
        "hypotheses": [{"classe": classes[i], "probabilite": float(probas[i])} for i in meilleures],
    }

    # Verrou 1 : plante hors du périmètre du modèle
    if classes[meilleures[0]] == CLASSE_AUTRE:
        reponse["statut"] = NON_PRISE_EN_CHARGE
        return reponse

    # Verrou 2 : confiance sur la plante
    plantes_des_classes = np.array([plante_de(c) for c in classes])
    confiances = {p: float(probas[plantes_des_classes == p].sum()) for p in PLANTES}
    plante = max(confiances, key=confiances.get)
    reponse["confiance_plante"] = confiances[plante]
    if confiances[plante] < seuil_plante:
        reponse["statut"] = PLANTE_NON_RECONNUE
        return reponse
    reponse["plante"] = PLANTES[plante][0]

    # Verrou 3 : confiance sur la maladie, parmi les classes de cette plante
    indices = np.where(plantes_des_classes == plante)[0]
    meilleure_classe = indices[probas[indices].argmax()]
    reponse["confiance_maladie"] = float(probas[meilleure_classe] / confiances[plante])
    if reponse["confiance_maladie"] < seuil_maladie:
        reponse["statut"] = MALADIE_INCERTAINE
        return reponse

    reponse["statut"] = DIAGNOSTIC
    reponse["classe"] = classes[meilleure_classe]
    return reponse
