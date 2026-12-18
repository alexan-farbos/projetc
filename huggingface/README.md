---
language: fr
license: mit
library_name: onnx
pipeline_tag: image-classification
tags:
  - onnx
  - efficientnet
  - plant-disease
  - agriculture
---

# Tomato Vision · diagnostic des maladies de feuilles (EfficientNet-B0, ONNX)

Modèle de vision qui reconnaît **une plante et sa maladie** à partir d'une photo de feuille, sans qu'on lui indique la plante. Il couvre 6 plantes (tomate, pomme de terre, poivron, maïs, pommier, vigne) et 27 classes maladie ou feuille saine, plus une classe **« autre »** pour les plantes hors périmètre.

Code, données et expériences : [github.com/alexan-farbos/tomato-vision](https://github.com/alexan-farbos/tomato-vision).

## Utilisation

Le fichier `effnet_b0_fonds.onnx` s'exécute avec `onnxruntime`, sans PyTorch. La liste des 28 classes est rangée dans ses métadonnées.

```python
import json

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image

chemin = hf_hub_download("alexan-farbos/projetc-diagnostic-plantes", "effnet_b0_fonds.onnx")
session = ort.InferenceSession(chemin)
classes = json.loads(session.get_modelmeta().custom_metadata_map["classes"])

# Prétraitement : RGB, 224 × 224, normalisation ImageNet, format (lot, canaux, hauteur, largeur)
image = Image.open("feuille.jpg").convert("RGB").resize((224, 224), Image.BILINEAR)
x = (np.asarray(image, dtype=np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
x = x.transpose(2, 0, 1)[None].astype(np.float32)

logits = session.run(None, {"image": x})[0][0]
probas = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
print(classes[probas.argmax()], f"{probas.max():.1%}")
```

Dans le service, les probabilités passent ensuite par une **règle de décision** qui refuse de répondre quand le modèle n'est pas assez sûr :

- la classe la plus probable est « autre » : plante non prise en charge ;
- la confiance sur la plante (somme des probabilités de ses classes) est inférieure à 70 % : plante non reconnue ;
- la maladie la plus probable représente moins de 60 % de la confiance sur la plante : maladie incertaine ;
- sinon : diagnostic complet.

## Entraînement

- **Architecture** : EfficientNet-B0 (`timm`), pré-entraîné sur ImageNet, entièrement fine-tuné.
- **Données** : [PlantVillage](https://arxiv.org/abs/1511.08060), version couleur. Les 27 classes des 6 plantes du projet (33 872 photos) et une classe « autre » (3 000 photos d'oranger, soja, pêcher, cerisier et courge). Découpage stratifié 70 / 15 / 15.
- **Augmentations** : recadrage aléatoire, retournements, rotation, variations de couleur, flou.
- **Fonds réalistes** : pendant l'entraînement, une image sur deux est découpée grâce à la version segmentée de PlantVillage, puis recollée sur une photo d'extérieur (jardin, pelouse, sous-bois...) issue de [Places365](http://places2.csail.mit.edu/).
- **Réglages** : 10 époques, AdamW (taux 3·10⁻⁴, décroissance des poids 10⁻²), OneCycleLR, lissage des étiquettes 0,1, lots de 64. Le modèle conservé est celui de la meilleure époque en F1 macro de validation.

## Résultats

| Jeu de test | Exactitude | F1 macro | Plante reconnue |
|---|---|---|---|
| Test labo (PlantVillage, 5 531 photos) | 99,2 % | 98,9 % | — |
| Test terrain ([PlantDoc](https://arxiv.org/abs/1911.10317), 2 242 photos) | 31,9 % | 26,4 % | 59,9 % |

Avec la règle de décision :

| Jeu d'images | Diagnostic donné | Refus | Justesse quand il répond |
|---|---|---|---|
| Validation (labo) | 91,2 % | 8,4 % | diagnostic exact : 99,7 % |
| Test terrain | 27,4 % | 67,4 % | diagnostic exact : 43,3 % · plante exacte : 83,9 % |
| Plantes inconnues (myrtillier, framboisier, fraisier) | 7,8 % | 91,6 % | — |

## Limites

- **Écart labo / terrain** : le modèle a appris sur des photos de laboratoire (une feuille seule, fond uni, bon éclairage). Sur de vraies photos de jardin, il se trompe beaucoup plus souvent. La règle de décision limite ce risque en refusant de répondre dans deux cas sur trois.
- **Périmètre fermé** : seules les 6 plantes et 27 classes apprises sont reconnues. Une autre plante peut recevoir à tort un diagnostic (7,8 % des plantes inconnues testées).
- **Une feuille par photo** : le modèle n'est pas conçu pour des photos de plantes entières ou de plusieurs feuilles.
- **Usage** : projet d'apprentissage. Ce modèle ne remplace pas l'avis d'un professionnel et ne doit pas guider seul un traitement des cultures.

## Licences des données

PlantVillage (CC BY-SA 3.0), PlantDoc (CC BY 4.0), Places365 (usage de recherche et d'enseignement non commercial).
