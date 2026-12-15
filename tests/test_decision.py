"""Tests de la règle de décision (verrous « autre », plante et maladie)."""

import numpy as np

from src.inference.decision import (DIAGNOSTIC, MALADIE_INCERTAINE, NON_PRISE_EN_CHARGE,
                                    PLANTE_NON_RECONNUE, decide)

CLASSES = [
    "Apple___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
    "autre",
]


def probas(**valeurs) -> np.ndarray:
    """Vecteur de probabilités à partir de valeurs nommées par classe (le reste à 0)."""
    vecteur = np.zeros(len(CLASSES))
    for classe, valeur in valeurs.items():
        vecteur[CLASSES.index(classe)] = valeur
    return vecteur


def test_autre_donne_non_prise_en_charge():
    reponse = decide(probas(autre=0.6, Tomato___healthy=0.4), CLASSES)
    assert reponse["statut"] == NON_PRISE_EN_CHARGE
    assert reponse["plante"] is None


def test_plante_peu_sure_est_refusee():
    reponse = decide(probas(Apple___healthy=0.45, Tomato___healthy=0.35, autre=0.20), CLASSES)
    assert reponse["statut"] == PLANTE_NON_RECONNUE
    assert reponse["confiance_plante"] == 0.45


def test_confiance_plante_additionne_ses_classes():
    # Aucune classe de tomate ne dépasse 70 %, mais la tomate dans son ensemble oui
    reponse = decide(probas(Tomato___Early_blight=0.50, Tomato___Late_blight=0.30, Apple___healthy=0.20),
                     CLASSES)
    assert reponse["plante"] == "Tomate"
    assert np.isclose(reponse["confiance_plante"], 0.80)


def test_maladie_incertaine():
    reponse = decide(probas(Tomato___Early_blight=0.45, Tomato___Late_blight=0.40, Apple___healthy=0.15),
                     CLASSES)
    assert reponse["statut"] == MALADIE_INCERTAINE
    assert reponse["plante"] == "Tomate"
    assert reponse["classe"] is None


def test_diagnostic_complet():
    reponse = decide(probas(Tomato___Late_blight=0.90, Tomato___Early_blight=0.05, autre=0.05), CLASSES)
    assert reponse["statut"] == DIAGNOSTIC
    assert reponse["plante"] == "Tomate"
    assert reponse["classe"] == "Tomato___Late_blight"
    assert [h["classe"] for h in reponse["hypotheses"]][0] == "Tomato___Late_blight"


def test_seuils_modifiables():
    vecteur = probas(Apple___healthy=0.55, Tomato___healthy=0.45)
    assert decide(vecteur, CLASSES)["statut"] == PLANTE_NON_RECONNUE
    assert decide(vecteur, CLASSES, seuil_plante=0.5)["statut"] == DIAGNOSTIC
