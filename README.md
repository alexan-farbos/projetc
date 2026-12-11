# 🌿 Projet C

> Nom provisoire, le nom définitif sera choisi plus tard.

**Projet C** reconnaît une plante et sa maladie à partir d'une simple photo de feuille, sans qu'on lui dise de quelle plante il s'agit.

## Le projet en bref

- **Côté IA** : un modèle de vision (EfficientNet-B0) fine-tuné pour reconnaître 6 plantes (tomate, pomme de terre, poivron, maïs, pommier, vigne) et leurs maladies. Une plante non prise en charge est refusée poliment.
- **Côté production (MLOps)** : une API FastAPI, une image Docker, un pipeline CI/CD avec GitHub Actions et un déploiement sur Azure.

## Avancement

- [x] Semaine 0 : préparation des outils
- [ ] Semaine 1 : données et modèle de référence
- [ ] Semaine 2 : fine-tuning et évaluation
- [ ] Semaine 3 : API et Docker
- [ ] Semaine 4 : CI/CD et Azure
- [ ] Semaine 5 : surveillance du modèle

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

- PlantVillage : Hughes, D. P. & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. [arXiv:1511.08060](https://arxiv.org/abs/1511.08060).
- PlantDoc (licence CC BY 4.0) : Singh, D. et al. (2020). *PlantDoc: A Dataset for Visual Plant Disease Detection*. [arXiv:1911.10317](https://arxiv.org/abs/1911.10317).

## Licence

Code sous licence MIT (voir le fichier `LICENSE`).
