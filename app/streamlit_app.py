"""Interface web de démonstration : dépôt d'une photo de feuille et affichage du diagnostic.

L'interface ne contient pas le modèle : elle envoie la photo à l'API et met
en forme sa réponse.

Lancement en local (l'API doit tourner sur le port 8000) :
    streamlit run app/streamlit_app.py
"""

import os

import requests
import streamlit as st

API = os.environ.get("PROJETC_API_URL", "http://localhost:8000")
DELAI = 30


def pourcent(valeur: float) -> str:
    return f"{valeur:.0%}".replace("%", " %")


@st.cache_data(ttl=600)
def plantes_reconnues() -> list[str]:
    return requests.get(f"{API}/classes", timeout=DELAI).json()["plantes"]


def afficher_conseil(conseil: dict) -> None:
    with st.expander("Fiche conseil", expanded=True):
        st.markdown(f"**Cause.** {conseil['cause']}")
        st.markdown(f"**Traitement.** {conseil['traitement']}")
        st.markdown(f"**Prévention.** {conseil['prevention']}")
        st.caption(conseil["avertissement"])


def afficher_hypotheses(hypotheses: list[dict]) -> None:
    st.markdown("**Les trois hypothèses les plus probables**")
    for hypothese in hypotheses:
        st.progress(hypothese["probabilite"], text=f"{hypothese['nom']} ({pourcent(hypothese['probabilite'])})")


def afficher_reponse(reponse: dict, plantes: list[str]) -> None:
    statut = reponse["statut"]
    if statut == "non_prise_en_charge":
        st.warning("Cette plante n'est pas encore prise en charge. "
                   f"Plantes reconnues : {', '.join(p.lower() for p in plantes)}.")
    elif statut == "plante_non_reconnue":
        st.warning("Je ne reconnais pas la plante avec assez de certitude pour donner un diagnostic. "
                   "Essayez une autre photo : une seule feuille, bien éclairée, qui remplit l'image.")
    else:
        st.success(f"Plante reconnue : **{reponse['plante']}** ({pourcent(reponse['confiance_plante'])})")
        if statut == "maladie_incertaine":
            st.info("Maladie incertaine : le modèle hésite entre plusieurs possibilités. "
                    "Consultez les hypothèses ci-dessous et vérifiez les symptômes.")
        elif reponse["classe"].endswith("___healthy"):
            st.success(f"Aucune maladie détectée : feuille saine ({pourcent(reponse['confiance_maladie'])})")
            afficher_conseil(reponse["conseil"])
        else:
            st.error(f"Maladie : **{reponse['maladie']}** ({pourcent(reponse['confiance_maladie'])})")
            afficher_conseil(reponse["conseil"])
    afficher_hypotheses(reponse["hypotheses"])


st.set_page_config(page_title="Projet C : diagnostic des plantes", page_icon="🌿")
st.title("🌿 Diagnostic des maladies des plantes")

try:
    plantes = plantes_reconnues()
except requests.RequestException:
    st.error(f"Le service de diagnostic ne répond pas ({API}). Vérifiez qu'il est démarré.")
    st.stop()

st.write(f"Déposez la photo d'une feuille, sans préciser la plante. Plantes reconnues : "
         f"{', '.join(p.lower() for p in plantes)}.")
st.caption("Conseil de prise de vue : photographiez une seule feuille, bien éclairée, "
           "en glissant si possible une feuille de papier blanc derrière elle.")

photo = st.file_uploader("Photo de la feuille", type=["jpg", "jpeg", "png"])
if photo is not None:
    colonne_image, colonne_resultat = st.columns([1, 2])
    colonne_image.image(photo, width="stretch")
    with colonne_resultat, st.spinner("Analyse en cours…"):
        try:
            reponse = requests.post(f"{API}/predict", timeout=DELAI,
                                    files={"file": (photo.name, photo.getvalue(), photo.type)})
        except requests.RequestException:
            st.error("Le service de diagnostic ne répond pas. Réessayez dans un instant.")
            st.stop()
        if reponse.status_code == 400:
            st.error(reponse.json()["detail"])
        elif reponse.ok:
            afficher_reponse(reponse.json(), plantes)
        else:
            st.error(f"Erreur du service ({reponse.status_code}).")
