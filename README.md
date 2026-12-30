# Petits VLMs : légender des images avec quantification (fp16, 8 bits, 4 bits)

Projet 7. Comparaison de deux petits modèles vision-langage, SmolVLM-Instruct et Qwen2-VL-2B-Instruct, en fp16, 8 bits et 4 bits, sur 200 images de Flickr8k, dans la limite de 12 Go de VRAM (GPU Tesla T4 sur Kaggle).

**Question :** que perd-on en qualité quand on quantifie un petit VLM, et que gagne-t-on en mémoire et en vitesse ?

## Équipe

| Membre | GitHub | Responsabilités |
|---|---|---|
| Manal Ourziq | [@Manal-o](https://github.com/Manal-o) | Mise en place du dépôt et de la structure, téléchargement et préparation des données (Flickr8k), chargement des modèles en fp16 / 8 bits / 4 bits, exécution des 6 configurations sur Colab et Kaggle, évaluation (BLEU-4, CIDEr, ROUGE-L, METEOR, VRAM, latence), figures et exemples, démonstration Gradio et vidéo, rédaction du rapport |
| Aya Matou | [@Aya-5-prog](https://github.com/Aya-5-prog) | Vérification des licences du jeu de données et des modèles (`docs/LICENCES.md`), réflexion éthique (`docs/ETHICS.md`), relecture du rapport, tests de la démonstration sur ses propres images, préparation et présentation d'une partie de la soutenance (éthique, limites) |

## Option choisie

- [x] **Option A** : légendes destinées à entraîner une LoRA (génération et évaluation des légendes ; l'entraînement de la LoRA n'a pas été réalisé, voir le rapport)
- [ ] Option B : jugement du VLM comparé aux humains

## Résultats principaux (200 images, Tesla T4)

| Modèle | Précision | CIDEr | BLEU-4 | ROUGE-L | METEOR | VRAM max (Go) | Taille (Go) | Latence (s/image) |
|---|---|---|---|---|---|---|---|---|
| Qwen2-VL | fp16 | 0,692 | 0,238 | 0,512 | 0,285 | 5,26 | 4,12 | 0,93 |
| Qwen2-VL | 8 bits | 0,738 | 0,250 | 0,518 | 0,283 | 2,58 | 2,28 | 3,44 |
| Qwen2-VL | 4 bits | 0,900 | 0,278 | 0,541 | 0,284 | 1,80 | 1,36 | 1,27 |
| SmolVLM | fp16 | 0,788 | 0,230 | 0,467 | 0,230 | 4,66 | 4,18 | 1,23 |
| SmolVLM | 8 bits | 0,762 | 0,244 | 0,470 | 0,235 | 3,98 | 2,28 | 4,68 |
| SmolVLM | 4 bits | 0,724 | 0,228 | 0,467 | 0,227 | 3,12 | 1,33 | 2,94 |

Constats :
- La quantification en 4 bits divise la taille des modèles par trois environ.
- Avec bitsandbytes, elle ralentit l'inférence (le 8 bits est environ 3,7 fois plus lent que le fp16).
- La qualité de SmolVLM baisse légèrement (CIDEr -8 % en 4 bits). Celle de Qwen2-VL monte, probablement parce que ses légendes deviennent plus courtes et plus proches des références.

Détails, figures et limites : voir le rapport dans `report/`. Les tableaux bruts sont dans `results/tables/` (`summary.csv`), les figures dans `results/figures/` et les exemples dans `results/examples/`.

## Démonstration

Application Gradio (`demo/app.py`) : charger une image, choisir le modèle et la précision, obtenir la légende, la VRAM maximale et la latence. Une vidéo est disponible dans `demo/Demonstration.mp4` (fichier trop lourd pour l'aperçu GitHub : utiliser « View raw » ou le télécharger).

## Installation et reproduction (Kaggle ou Colab, GPU T4)

```bash
git clone https://github.com/Manal-o/vlm-quantization-project.git
cd vlm-quantization-project
pip install -r requirements.txt
python data/download_flickr8k.py --n 200
python -c "from src.run_captioning import run; run()"
```

- Évaluation : `notebooks/04_evaluation.ipynb` (ou `src/eval_captions.py`).
- Démo : `python demo/app.py` (un lien public Gradio s'affiche dans la console).

Les expériences finales ont été exécutées sur Kaggle (une seule carte T4). Les résultats bruts sont dans `results/tables/`.

## Structure du dépôt

| Dossier | Contenu |
|---|---|
| `notebooks/` | 01 données, 02 baseline, 03 modèles et quantification, 04 évaluation, 05 démo |
| `src/` | Code réutilisable (`models.py`, `run_captioning.py`, `eval_captions.py`, `metrics.py`) |
| `configs/` | Paramètres des expériences (`default.yaml`) |
| `data/` | Script de téléchargement et fiche des données (sans données lourdes) |
| `results/` | Tableaux (`tables/`), figures (`figures/`), exemples (`examples/`) |
| `demo/` | Application Gradio et vidéo |
| `report/` | Rapport final |
| `docs/` | Fiche modèle, réflexion éthique, licences |

## Limites

- 200 images évaluées (le sujet recommande 500 à 2 000), à cause des quotas de calcul gratuit.
- Une seule consigne et une seule exécution par configuration.
- Métriques calculées avec une tokenisation simple : comparables entre nos configurations, pas aux valeurs publiées.
- Pas d'évaluation humaine, pas d'entraînement de LoRA.

## Licences

Jeu de données et modèles : voir `docs/` et `data/DATA_CARD.md` (à confirmer sur les pages Hugging Face avant tout usage hors projet).

## Règles de l'équipe

Commits réguliers et précis, tâches réparties par issues, pas de gros fichiers de données ou de modèles dans Git.