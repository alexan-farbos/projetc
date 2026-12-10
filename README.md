# 🌿 Projet C

> Nom provisoire, le nom définitif sera choisi plus tard.

**Projet C** reconnaît une plante et sa maladie à partir d'une simple photo de feuille, sans qu'on lui dise de quelle plante il s'agit.

## Le projet en bref

- **Côté IA** : un modèle de vision (EfficientNet-B0) fine-tuné pour reconnaître 6 plantes (tomate, pomme de terre, poivron, maïs, pommier, vigne) et leurs maladies. Une plante non prise en charge est refusée poliment.
- **Côté production (MLOps)** : une API FastAPI, une image Docker, un pipeline CI/CD avec GitHub Actions, un déploiement sur Azure et des manifestes Kubernetes.

## Avancement

- [x] Semaine 0 : préparation des outils
- [ ] Semaine 1 : données et modèle de référence
- [ ] Semaine 2 : fine-tuning et évaluation
- [ ] Semaine 3 : API et Docker
- [ ] Semaine 4 : CI/CD et Azure
- [ ] Semaine 5 : Kubernetes et surveillance

## Licence

Code sous licence MIT (voir le fichier `LICENSE`).
