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

Pour télécharger les données (il faut un compte Kaggle) :

```bash
pip install -r requirements.txt
kaggle auth login
kaggle datasets download abdallahalidev/plantvillage-dataset -p data/raw --unzip
python -m src.data.count_images   # vérifie le nombre de photos par classe
```

Les données ne sont pas versionnées dans ce dépôt.

Source : Hughes, D. P. & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. [arXiv:1511.08060](https://arxiv.org/abs/1511.08060).

## Licence

Code sous licence MIT (voir le fichier `LICENSE`).
