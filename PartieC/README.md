# Troisième phase — Guidance, évaluation et démonstration

Ce dossier contient la Classifier-Free Guidance (CFG), l'évaluation quantitative (FID, KID, précision de classification, diversité), l'analyse qualité / diversité / vitesse et la démo Gradio.

## Fichiers

| Fichier | Rôle |
|---|---|
| `guidance.py` | CFG : `ddim_sample(..., w)` et `ddpm_sample(..., w)`. `python guidance.py` lance une auto-vérification qui doit afficher `OK`. |
| `classifier.py` | Entraîne le classifieur Fashion-MNIST qui sert aux métriques. Il est sauvegardé dans `checkpoints/classifier.pt` (précision de 93,64 % sur le test). |
| `generate.py` | Génère 500 images (50 par classe) pour chaque configuration du plan d'expériences, à partir du même bruit initial. Les fichiers vont dans `samples/` (fournis). |
| `timing.py` | Chronomètre les mêmes configurations (100 images, minimum de plusieurs répétitions). Résultats dans `results/timing.csv`. |
| `evaluate.py` | Calcule les métriques et produit les figures dans `results/` (`metrics.csv`, `metrics.json`, figures `.png`). |
| `app.py` | Démo Gradio : on choisit la classe, le sampler, le nombre de pas, `w` et le nombre d'images. Elle affiche les images et le temps de génération. Un second onglet, « Débruitage pas à pas », anime la génération du bruit pur jusqu'à l'image finale (image en cours xₜ et prédiction x̂₀ à chaque pas, puis une frise récapitulative). |

`guidance.py` réutilise `../PartieA` (modèle, schedule) et `../PartieB` (samplers) sans les modifier.

## Utiliser la CFG

```python
import torch
from guidance import load_model, ddim_sample, DEFAULT_CKPT
model, diff, cfg = load_model(DEFAULT_CKPT, "cpu")
y = torch.full((16,), 3)                            # classe 3 = Robe
x = ddim_sample(model, diff, y, steps=50, w=3.0)    # w=1 : sans guidance, w=0 : inconditionnel
```

## Tout relancer (depuis ce dossier)

```
pip install torch torchvision torch-fidelity scipy matplotlib gradio
python guidance.py          # doit afficher OK
python classifier.py        # environ 30 min sur CPU (télécharge Fashion-MNIST dans data/)
python generate.py          # plusieurs heures sur CPU ; samples/ est déjà fourni
python timing.py
python evaluate.py          # environ 20 min sur CPU la première fois (caractéristiques Inception des 10 000 images de test)
python app.py               # http://127.0.0.1:7860   (--share sur Colab)
```

- Les métriques et les temps du rapport ont été obtenus **sur CPU** (pas de GPU disponible), avec 500 images par configuration (voir le chapitre « Résultats » du rapport).
- Avec un GPU, `generate.py --per_class 500` permet des échantillons plus grands et des FID plus fiables.
- Les caractéristiques Inception sont celles de `torch-fidelity` (poids identiques à ceux de `torchmetrics`).
