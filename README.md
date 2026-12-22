# Génération d'images conditionnelle à l'aide d'un modèle de diffusion

Génération d'images conditionnelle sur **Fashion-MNIST** avec un U-Net conditionnel entraîné comme modèle de diffusion (DDPM), samplers **DDPM / DDIM**, **Classifier-Free Guidance**, évaluation quantitative (FID, KID, précision de classification, diversité) et démonstration **Gradio**.

## Contenu

```
├── PartieA/                 phase 1 : données, modèle, diffusion, entraînement
│   ├── data.py, diffusion.py, model.py, train.py
│   ├── checkpoints/         modèle 5 classes
│   └── checkpoints_full/    modèle 10 classes, 40 époques (utilisé ensuite)
├── PartieB/                 phase 2 : sampling DDPM / DDIM et accélération
│   ├── sampling.py          load_model, ddpm_sample, ddim_sample
│   ├── benchmark.py         5 / 10 / 20 / 50 / 100 / 1000 pas
│   ├── Sampling_Colab.ipynb notebook Colab
│   └── results/             grilles, courbes, results.csv
└── PartieC/                 phase 3 : guidance, évaluation, démonstration
    ├── guidance.py          Classifier-Free Guidance (DDPM / DDIM)
    ├── classifier.py        classifieur Fashion-MNIST (métriques)
    ├── generate.py, timing.py
    ├── evaluate.py          FID, KID, précision, diversité, figures
    ├── app.py               démo Gradio
    └── results/             metrics.csv, timing.csv, figures
```

## Installation

```
pip install torch torchvision torch-fidelity scipy matplotlib gradio
```

Fashion-MNIST est téléchargé automatiquement par `torchvision` lors du premier lancement.

## Démarrage rapide

Depuis la racine du dépôt :

```
cd PartieB
python sampling.py          # auto-vérification des samplers : affiche OK
python benchmark.py --per_class 10   # 100 images par configuration (GPU conseillé), réécrit results/

cd ../PartieC
python guidance.py          # auto-vérification de la guidance : affiche OK
python app.py               # démo sur http://127.0.0.1:7860
```

Pour reproduire la phase 3, voir [`PartieC/README.md`](PartieC/README.md).

## Partie B : accélération du sampling

100 images générées sur GPU, à partir du même bruit initial :

| Pas | DDPM (s) | DDIM (s) | RMSE DDIM vs 1000 pas |
|---:|---:|---:|---:|
| 5 | 0,117 | 0,115 | 0,0895 |
| 10 | 0,226 | 0,234 | 0,0499 |
| 20 | 0,458 | 0,469 | 0,0272 |
| 50 | 1,158 | 1,187 | 0,0122 |
| 100 | 2,320 | 2,382 | 0,0059 |
| 1000 | 23,590 | 24,088 | référence |

À nombre de pas égal, les deux samplers ont le même coût : le gain vient de la réduction du nombre de pas. DDIM à 50 pas est environ 20 fois plus rapide que DDPM à 1000 pas.

![Images DDIM selon le nombre de pas](PartieB/results/compare_DDIM.png)
