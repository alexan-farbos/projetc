"""Interface web de démonstration, sous forme de conversation : l'utilisateur
envoie la photo d'une feuille et reçoit le diagnostic en réponse.

L'interface ne contient pas le modèle : elle envoie la photo à l'API et met
en forme sa réponse.

Lancement en local (l'API doit tourner sur le port 8000) :
    streamlit run app/streamlit_app.py
"""

import os
from pathlib import Path

import requests
import streamlit as st

API = os.environ.get("PROJETC_API_URL", "http://localhost:8000")
DELAI = 30
LOGO = str(Path(__file__).parent / "logo.png")


def pourcent(valeur: float) -> str:
    return f"{valeur:.0%}".replace("%", " %")


@st.cache_data(ttl=600)
def plantes_reconnues() -> list[str]:
    return requests.get(f"{API}/classes", timeout=DELAI).json()["plantes"]


def liste_plantes(plantes: list[str]) -> str:
    return ", ".join(p.lower() for p in plantes)


def accueil(plantes: list[str]) -> str:
    return (f"Bonjour ! Envoyez-moi la photo d'une feuille et je vous dis de quelle plante il s'agit "
            f"et si elle est malade. Je reconnais : {liste_plantes(plantes)}.\n\n"
            "Pour un meilleur résultat : une seule feuille, bien éclairée, si possible devant "
            "une feuille de papier blanc.")


def texte_diagnostic(reponse: dict, plantes: list[str]) -> str:
    """Réponse de l'API -> phrase de l'assistant."""
    statut = reponse["statut"]
    if statut == "non_prise_en_charge":
        return ("Je ne connais pas encore cette plante, je préfère ne pas me prononcer. "
                f"Je reconnais : {liste_plantes(plantes)}.")
    if statut == "plante_non_reconnue":
        return ("Je ne reconnais pas la plante avec assez de certitude pour donner un diagnostic. "
                "Essayez une autre photo : une seule feuille, bien éclairée, qui remplit l'image.")
    plante = f"C'est une feuille de **{reponse['plante'].lower()}** ({pourcent(reponse['confiance_plante'])})."
    if statut == "maladie_incertaine":
        return (f"{plante}\n\nJ'hésite en revanche sur la maladie : regardez les hypothèses "
                "ci-dessous et comparez avec les symptômes.")
    if reponse["classe"].endswith("___healthy"):
        return f"{plante}\n\nElle semble **saine** ({pourcent(reponse['confiance_maladie'])})."
    return f"{plante}\n\nDiagnostic : **{reponse['maladie']}** ({pourcent(reponse['confiance_maladie'])})."


def afficher_details(reponse: dict) -> None:
    if "conseil" in reponse:
        conseil = reponse["conseil"]
        with st.expander("Fiche conseil"):
            st.markdown(f"**Cause.** {conseil['cause']}")
            st.markdown(f"**Traitement.** {conseil['traitement']}")
            st.markdown(f"**Prévention.** {conseil['prevention']}")
            st.caption(conseil["avertissement"])
    with st.expander("Les trois hypothèses les plus probables"):
        for hypothese in reponse["hypotheses"]:
            st.progress(hypothese["probabilite"], text=f"{hypothese['nom']} ({pourcent(hypothese['probabilite'])})")


def afficher(message: dict) -> None:
    avatar = LOGO if message["role"] == "assistant" else None
    with st.chat_message(message["role"], avatar=avatar):
        if "photo" in message:
            st.image(message["photo"], width=240)
        if message.get("texte"):
            st.markdown(message["texte"])
        if "reponse" in message:
            afficher_details(message["reponse"])


def diagnostiquer(photo, plantes: list[str]) -> dict:
    """Envoie la photo à l'API et prépare le message de l'assistant."""
    try:
        reponse = requests.post(f"{API}/predict", timeout=DELAI,
                                files={"file": (photo.name, photo.getvalue(), photo.type)})
    except requests.RequestException:
        return {"role": "assistant", "texte": "Le service de diagnostic ne répond pas. Réessayez dans un instant."}
    if reponse.status_code == 400:
        return {"role": "assistant", "texte": reponse.json()["detail"]}
    if not reponse.ok:
        return {"role": "assistant", "texte": f"Erreur du service ({reponse.status_code})."}
    resultat = reponse.json()
    return {"role": "assistant", "texte": texte_diagnostic(resultat, plantes), "reponse": resultat}


st.set_page_config(page_title="Tomato Vision : diagnostic des plantes", page_icon=LOGO)
st.image(LOGO, width=96)
st.title("Tomato Vision")
st.caption("Diagnostic des maladies de plantes à partir d'une photo de feuille")

try:
    plantes = plantes_reconnues()
except requests.RequestException:
    st.error(f"Le service de diagnostic ne répond pas ({API}). Vérifiez qu'il est démarré.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "texte": accueil(plantes)}]

for message in st.session_state.messages:
    afficher(message)

envoi = st.chat_input("Ajoutez la photo d'une feuille", accept_file=True, file_type=["jpg", "jpeg", "png"])
if envoi:
    photo = envoi.files[0] if envoi.files else None
    message_utilisateur = {"role": "user", "texte": envoi.text}
    if photo is not None:
        message_utilisateur["photo"] = photo.getvalue()
    st.session_state.messages.append(message_utilisateur)
    afficher(message_utilisateur)

    if photo is None:
        reponse = {"role": "assistant", "texte": "Je ne sais lire que des photos : ajoutez celle d'une feuille "
                                                 "avec le bouton à gauche de la zone de saisie."}
    else:
        with st.spinner("Analyse en cours…"):
            reponse = diagnostiquer(photo, plantes)
    st.session_state.messages.append(reponse)
    afficher(reponse)
