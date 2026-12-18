<p align="center">
  <img src="assets/logo.png" width="160" alt="Logo de Tomato Vision : une tomate aux grands yeux verts">
</p>

# Tomato Vision

**Tomato Vision** reconnaît une plante et sa maladie à partir d'une simple photo de feuille, sans qu'on lui dise de quelle plante il s'agit.

![Démonstration : une photo de feuille de pommier envoyée dans le chat, diagnostiquée comme atteinte de rouille, avec la fiche conseil](docs/demo.gif)

## Le projet en bref

- **Côté IA** : un modèle de vision (EfficientNet-B0) fine-tuné pour reconnaître 6 plantes (tomate, pomme de terre, poivron, maïs, pommier, vigne) et leurs maladies. Une plante non prise en charge est refusée poliment.
- **Côté production (MLOps)** : une API FastAPI, une image Docker, un pipeline CI/CD avec GitHub Actions, un déploiement sur Azure et une surveillance du modèle en production.

## Avancement

- [x] Semaine 0 : préparation des outils
- [x] Semaine 1 : données et modèle de référence
- [x] Semaine 2 : fine-tuning et évaluation
- [x] Semaine 3 : API et Docker
- [x] Semaine 4 : CI/CD et Azure
- [x] Semaine 5 : surveillance du modèle

## Architecture

```mermaid
flowchart LR
    U([Utilisateur]) -->|photo de feuille| APP["Interface web<br/>Streamlit"]
    APP -->|POST /predict| API["API FastAPI<br/>modèle ONNX + règle de décision"]
    API -->|diagnostic + fiche conseil| APP
    API -->|une ligne par prédiction| J[("Journal des prédictions<br/>Azure Files")]
    J --> D["Contrôle de dérive<br/>drift_check.py"]
    HF[("Hugging Face<br/>modèle ONNX")] -.-> CI
    GH["git push sur main"] --> CI["GitHub Actions<br/>tests → images → déploiement"]
    CI -->|images Docker| GHCR[("GitHub Container Registry")]
    GHCR -.-> APP
    GHCR -.-> API
```

En production, l'interface et l'API tournent chacune dans un conteneur sur **Azure Container Apps**. Seule l'interface est exposée sur Internet ; l'API n'est joignable que depuis l'environnement Azure.

## Lancer le projet en local

Il faut Docker. Le modèle n'est pas versionné dans le dépôt : on le télécharge depuis Hugging Face, puis on lance l'API et l'interface ensemble.

```bash
git clone https://github.com/alexan-farbos/tomato-vision.git && cd tomato-vision
curl -L --create-dirs -o models/effnet_b0_fonds.onnx \
    https://huggingface.co/alexan-farbos/projetc-diagnostic-plantes/resolve/main/effnet_b0_fonds.onnx
docker compose up --build   # interface : http://localhost:8501 · API : http://localhost:8000/docs
```

Pour développer sans Docker (Python 3.11) : `pip install -r requirements.txt`, puis `uvicorn src.api.main:app --reload` et `pytest -v`. Les sections suivantes détaillent chaque partie.

## Données

Le modèle apprend sur **PlantVillage** (version couleur), dont on garde les 27 classes des 6 plantes du projet, soit 33 872 photos.
Une 28ᵉ classe, « autre », regroupe 3 000 photos d'espèces PlantVillage hors projet (oranger, soja, pêcher, cerisier, courge) : le modèle apprend ainsi à reconnaître une plante qu'il ne doit pas diagnostiquer.

Pour télécharger les données (il faut un compte Kaggle) :

```bash
pip install -r requirements.txt
kaggle auth login
kaggle datasets download abdallahalidev/plantvillage-dataset -p data/raw --unzip
python -m src.data.count_images   # vérifie le nombre de photos par classe
python -m src.data.make_splits    # découpage 70/15/15 stratifié, 28 classes -> data/splits.csv
```

Pour mesurer le comportement du modèle sur de vraies photos, prises hors laboratoire, un **test terrain** est construit à partir de **PlantDoc**. Les noms de classes PlantDoc sont convertis en classes PlantVillage par `configs/classes_mapping.yaml`.

```bash
git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset data/raw/plantdoc
python -m src.data.make_field_test     # -> data/test_terrain.csv
python -m src.data.make_unknown_test   # -> data/test_inconnues.csv
```

Le test « plantes inconnues » rassemble des espèces absentes à la fois des 27 classes et de la classe « autre » (myrtillier, framboisier, fraisier), en photos de laboratoire et de terrain. Il mesure la capacité du modèle à refuser une plante qu'il ne connaît pas.

Les images ne sont pas versionnées dans ce dépôt : seules les listes `data/splits.csv`, `data/test_terrain.csv` et `data/test_inconnues.csv` le sont.

Sources :

- PlantVillage (domaine public, CC0 1.0) : Hughes, D. P. & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. [arXiv:1511.08060](https://arxiv.org/abs/1511.08060).
- Places365 (fonds utilisés à l'entraînement, usage réservé à la recherche et à l'enseignement, non commercial) : Zhou, B. et al. (2017). *Places: A 10 million Image Database for Scene Recognition*. IEEE TPAMI.
- PlantDoc (licence CC BY 4.0) : Singh, D. et al. (2020). *PlantDoc: A Dataset for Visual Plant Disease Detection*. [arXiv:1911.10317](https://arxiv.org/abs/1911.10317).

## Modèle et résultats

Le modèle est un **EfficientNet-B0** pré-entraîné sur ImageNet (bibliothèque `timm`), adapté aux 28 classes du projet. Les entraînements se font sur GPU dans des notebooks Kaggle, à partir du code de `src/`.

| Notebook | Contenu |
|---|---|
| `notebooks/01_exploration.ipynb` | Exploration des données : tailles d'images, répartition et déséquilibre des classes |
| `notebooks/02_baseline.ipynb` | Modèle de référence : réseau gelé, seule la dernière couche est entraînée |
| `notebooks/03_finetuning.ipynb` | Fine-tuning complet avec augmentations de données, suivi des essais avec MLflow |
| `notebooks/04_detourage.ipynb` | Détourage des feuilles avec rembg avant le diagnostic : impact sur le test terrain |
| `notebooks/05_fonds.ipynb` | Entraînement avec des feuilles recollées sur des fonds réalistes (Places365) |
| `notebooks/06_decision.ipynb` | Règle de décision : quand le service donne un diagnostic et quand il refuse de répondre |

| Modèle | Test labo (exactitude / F1 macro) | Test terrain (exactitude / F1 macro) |
|---|---|---|
| Baseline (réseau gelé) | 94,3 % / 93,7 % | 18,4 % / 12,8 % |
| Fine-tuning + augmentations | 99,7 % / 99,6 % | 22,9 % / 19,0 % |
| Fine-tuning + augmentations + fonds réalistes | 99,2 % / 98,9 % | **31,9 % / 26,4 %** |

Le modèle est quasi parfait sur des photos de laboratoire (feuille seule sur fond uni), mais beaucoup moins fiable sur des photos prises au jardin. Réduire cet écart est l'objectif des expériences suivantes.

**Détourage des feuilles.** Une première piste consistait à retirer le fond des photos de terrain avec rembg (U²-Net) avant le diagnostic, pour qu'elles ressemblent aux photos de laboratoire :

| Version | Test terrain (exactitude / F1 macro) | Plante reconnue | Temps ajouté |
|---|---|---|---|
| Photo telle quelle | 22,8 % / 18,9 % | 50,9 % | — |
| Photo détourée (rembg) | 16,3 % / 14,8 % | 45,8 % | 0,7 s par photo |

Le détourage dégrade les résultats : sur des photos réelles, il garde parfois la mauvaise feuille ou coupe la zone malade. Il n'est donc pas utilisé dans le service.

**Fonds réalistes à l'entraînement.** L'approche inverse fonctionne : pendant l'entraînement, une image sur deux est découpée grâce à la version segmentée de PlantVillage, puis recollée sur une photo de jardin, de pelouse ou de sous-bois issue de [Places365](http://places2.csail.mit.edu/) (13 catégories de scènes extérieures). Le modèle apprend à reconnaître la feuille indépendamment du décor : l'exactitude sur le terrain passe de 22,9 % à 31,9 % et la plante est reconnue sur 59,9 % des photos de terrain, pour une perte de 0,5 point en laboratoire. C'est le modèle retenu.

**Règle de décision.** Un modèle de classification donne toujours une réponse, même devant une photo qu'il ne comprend pas. La fonction `decide()` (`src/inference/decision.py`) ajoute donc trois verrous avant de répondre :

1. la classe la plus probable est « autre » → **plante non prise en charge** ;
2. la confiance sur la plante (somme des probabilités de ses classes) est inférieure à 70 % → **plante non reconnue** ;
3. la maladie la plus probable représente moins de 60 % de la confiance sur la plante → **maladie incertaine** (la plante est donnée, pas la maladie) ;
4. sinon → **diagnostic** complet, avec les trois hypothèses les plus probables.

| Jeu d'images | Diagnostic donné | Plante nommée | Refus | Justesse quand il répond |
|---|---|---|---|---|
| Validation (labo) | 91,2 % | 91,7 % | 8,4 % | diagnostic exact : 99,7 % |
| Test terrain | 27,4 % | 32,6 % | 67,4 % | diagnostic exact : 43,3 % · plante exacte : 83,9 % |
| Plantes inconnues | 7,8 % | 8,4 % | 91,6 % | — |

Sur le terrain, le service répond moins souvent, mais quand il nomme une plante il se trompe rarement, et il rejette la grande majorité des plantes qu'il ne connaît pas. Les tests de la règle se lancent avec `pytest`.

Chaque entraînement est enregistré avec **MLflow** (paramètres, courbes, scores) dans `models/mlflow.db`. Pour comparer les essais dans le navigateur :

```bash
mlflow ui --backend-store-uri sqlite:///models/mlflow.db
```

**Export ONNX.** Le modèle retenu est converti au format [ONNX](https://onnx.ai/) pour être servi avec `onnxruntime`, sans PyTorch. Le script vérifie que la version ONNX donne les mêmes probabilités que PyTorch sur 20 photos du test terrain (écart maximal inférieur à 10⁻⁶) et range la liste des classes dans les métadonnées du fichier :

```bash
python -m src.inference.export_onnx
```

**Publication.** Le modèle ONNX est publié sur Hugging Face, avec sa fiche (données, scores, limites) : [alexan-farbos/projetc-diagnostic-plantes](https://huggingface.co/alexan-farbos/projetc-diagnostic-plantes). La fiche est versionnée dans `huggingface/README.md`. Pour publier une nouvelle version (après `hf auth login`) :

```bash
hf upload alexan-farbos/projetc-diagnostic-plantes models/effnet_b0_fonds.onnx effnet_b0_fonds.onnx
hf upload alexan-farbos/projetc-diagnostic-plantes huggingface/README.md README.md
```

## Service de diagnostic (API)

Le modèle ONNX est servi par une API **FastAPI** (`src/api/`). Il est chargé une seule fois au démarrage ; chaque photo est redimensionnée en 224×224, normalisée, puis passée au modèle et à la règle de décision.

| Route | Rôle |
|---|---|
| `GET /health` | Vérifie que le service est démarré et que le modèle est chargé |
| `GET /classes` | Liste les 6 plantes et les 27 classes reconnues |
| `POST /predict` | Diagnostique une photo de feuille (JPG ou PNG), sans préciser la plante |

La réponse de `/predict` contient le statut de la règle de décision, la plante, la maladie, les niveaux de confiance, les trois hypothèses les plus probables et, quand une maladie est identifiée, une fiche conseil (cause, traitement, prévention) tirée de `src/api/conseils.json`. Un fichier illisible renvoie une erreur 400.

Chaque prédiction est ajoutée au journal `logs/predictions.jsonl` (date, statut, classe, confiances, temps de calcul), sans conserver la photo. Ce journal sert à surveiller le modèle dans le temps (voir « Surveillance du modèle »).

```bash
uvicorn src.api.main:app --reload   # documentation interactive : http://localhost:8000/docs
pytest -v                           # tests de la règle de décision et de l'API
```

### Image Docker

Le service est empaqueté dans une image Docker légère (`python:3.11-slim`) qui ne contient que l'API, la règle de décision et le modèle ONNX, sans PyTorch. Les versions des dépendances sont figées dans `requirements-api.txt`, et le service tourne avec un utilisateur sans droits d'administration.

```bash
docker build -t projetc:latest .
docker run --rm -p 8000:8000 projetc:latest   # puis http://localhost:8000/docs
```

Mesures sur un Mac Apple Silicon, service dans son conteneur, deux séries de 100 requêtes successives envoyées par `python -m src.api.mesure_latence` (aller-retour HTTP complet) :

| Mesure | Valeur |
|---|---|
| Temps de réponse médian | 9 à 16 ms |
| Temps de réponse au 95ᵉ centile | 19 à 39 ms |
| Taille de l'image de l'API (compressée / sur disque) | 122 Mo / 496 Mo |
| Taille de l'image de l'interface (compressée / sur disque) | 187 Mo / 845 Mo |

### Interface web

Une interface **Streamlit** (`app/streamlit_app.py`) se présente comme une conversation : l'utilisateur envoie la photo d'une feuille, et l'assistant répond avec la plante reconnue, la maladie, la fiche conseil et les trois hypothèses les plus probables, ou explique pourquoi il ne peut pas se prononcer. Elle ne contient pas le modèle : elle appelle l'API.

`docker-compose.yml` lance les deux services ensemble. L'interface attend que l'API soit en bonne santé avant de démarrer, et le journal des prédictions est conservé dans un volume Docker.

```bash
docker compose up --build   # API : http://localhost:8000/docs · interface : http://localhost:8501
```

## Intégration et déploiement continus

Le service est en ligne sur **Azure Container Apps** : https://projetc-app.mangorock-4f7263c0.francecentral.azurecontainerapps.io (le premier chargement peut prendre une vingtaine de secondes, le temps que le service démarre).

Le workflow GitHub Actions `.github/workflows/ci.yml` s'exécute à chaque push :

| Étape | Rôle |
|---|---|
| `tests` | Installe les dépendances de l'API, télécharge le modèle ONNX depuis Hugging Face et lance `pytest` |
| `images` | Sur `main`, si les tests passent : construit les images de l'API et de l'interface et les publie sur GitHub Container Registry (`ghcr.io`), étiquetées `latest` et avec l'identifiant du commit |
| `deploiement` | Met à jour les deux applications Azure avec les images du commit |

Sur Azure, les deux conteneurs partagent un même environnement Container Apps. Seule l'interface est accessible depuis Internet ; l'API n'est joignable que depuis l'environnement. Chaque application s'arrête quand elle ne reçoit plus de visite et redémarre à la première requête.

GitHub Actions se connecte à Azure par OIDC (identité fédérée) : aucun mot de passe n'est stocké, et l'identité utilisée n'a de droits que sur le groupe de ressources du projet.

Sur Azure, le dossier `logs/` de l'API est un partage **Azure Files** monté dans le conteneur : le journal des prédictions survit aux redémarrages et aux mises en veille.

## Surveillance du modèle

Un modèle peut se dégrader en production sans qu'aucune erreur n'apparaisse : il suffit que les photos envoyées ne ressemblent plus à celles de l'entraînement. Le script `src/monitoring/drift_check.py` lit le journal des prédictions des 7 derniers jours et compare trois indicateurs à une référence :

| Indicateur | Référence | Alerte si |
|---|---|---|
| Confiance moyenne sur la plante | 61,4 % | baisse de plus de 10 points |
| Réponses incertaines (plante non reconnue ou maladie incertaine) | 58,9 % | hausse de plus de 15 points |
| Plantes non prises en charge | 13,7 % | hausse de plus de 15 points |

La référence (`src/monitoring/reference.json`, calculée par `src/monitoring/reference.py`) est mesurée sur le test terrain, dont les photos ressemblent davantage à celles des utilisateurs que le jeu de validation. Le script affiche aussi la répartition des plantes reconnues, ne conclut qu'à partir de 30 prédictions et renvoie un code de sortie 1 en cas d'alerte.

```bash
python -m src.monitoring.drift_check --journal logs/predictions.jsonl   # --jours 0 pour tout le journal
```

Pour contrôler le service en ligne, on télécharge d'abord le journal depuis Azure Files :

```bash
az storage file download --account-name stprojetc2026 --share-name journal \
    --path predictions.jsonl --dest logs/azure.jsonl
python -m src.monitoring.drift_check --journal logs/azure.jsonl
```

**Simulation d'une dérive.** `src/monitoring/simuler_derive.py` envoie à l'API 50 photos réelles de plantes que le modèle ne connaît pas (myrtillier, framboisier, fraisier, tirées de PlantDoc). Résultat :

| Indicateur | Simulation | Référence |
|---|---|---|
| Confiance moyenne sur la plante | 46,0 % | 61,4 % |
| Réponses incertaines | 76,0 % | 58,9 % |
| Plantes non prises en charge | 20,0 % | 13,7 % |

Le script lève l'alerte : confiance en baisse de 15,5 points et réponses incertaines en hausse de 17,1 points.

**Limite.** Sur 50 prédictions seulement, les indicateurs varient beaucoup d'un échantillon à l'autre : un tirage de photos terrain ordinaires peut, plus rarement, dépasser lui aussi un seuil. Les seuils sont un compromis entre fausses alertes et dérives manquées.

## Limites et pistes d'amélioration

- **Écart entre le laboratoire et le jardin.** Le modèle atteint 99 % sur des photos de laboratoire mais 32 % sur des photos de terrain. Il apprend sur des feuilles isolées sur fond uni ; les fonds réalistes réduisent l'écart sans le combler. La piste la plus prometteuse est d'ajouter de vraies photos de jardin à l'entraînement.
- **Un service prudent.** Sur le terrain, il refuse de répondre pour environ deux photos sur trois. C'est un choix : mieux vaut « je ne sais pas » qu'un faux diagnostic. Les seuils de la règle de décision peuvent être réglés selon l'usage.
- **Six plantes seulement.** Les autres espèces sont refusées. Ajouter une plante demande ses photos, un réentraînement et une nouvelle référence de surveillance ; la CI/CD redéploie ensuite le service.
- **Test terrain imparfait.** PlantDoc contient des photos trouvées sur Internet, parfois mal étiquetées, et ne couvre que 22 des 28 classes.
- **Surveillance simple.** La détection de dérive repose sur la confiance du modèle et la part de refus, faute de vraies étiquettes en production ; sur peu de prédictions, elle peut donner de fausses alertes.
- **Fiches conseil indicatives.** Elles ne remplacent pas l'avis d'un professionnel.

## Licence

Code sous licence MIT (voir le fichier `LICENSE`).
