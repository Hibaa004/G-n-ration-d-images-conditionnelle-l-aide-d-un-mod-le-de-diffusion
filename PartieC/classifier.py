"""Troisième phase — Classifieur Fashion-MNIST utilisé pour l'évaluation.

Sert à deux mesures :
  - précision de classification des images générées (conformité à la classe demandée) ;
  - caractéristiques (avant-dernière couche, 128 dimensions) pour un FID « Fashion »
    et pour la diversité intra-classe.

Entraîné sur les 60 000 images d'entraînement de Fashion-MNIST, avec la même
normalisation que data.py (pixels dans [-1, 1]), donc directement applicable
aux sorties des samplers.
"""
import os
import json
import time
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F

import guidance  # noqa: F401  (configure sys.path vers le code de la première phase)
from data import get_dataloader  # première phase

HERE = os.path.dirname(os.path.abspath(__file__))
CLF_PATH = os.path.join(HERE, "checkpoints", "classifier.pt")
DATA_ROOT = os.path.join(HERE, "data")


class FashionCNN(nn.Module):
    def __init__(self, num_classes=10, feat_dim=128):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.conv = nn.Sequential(block(1, 32), block(32, 64))          # 28 -> 14 -> 7
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, feat_dim), nn.ReLU())
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(feat_dim, num_classes)

    def features(self, x):
        return self.fc(self.conv(x))

    def forward(self, x):
        return self.head(self.drop(self.features(x)))


def load_classifier(path=CLF_PATH, device="cpu"):
    clf = FashionCNN().to(device)
    clf.load_state_dict(torch.load(path, map_location=device)["state_dict"])
    return clf.eval()


def loaders(batch_size=128):
    kw = dict(classes=list(range(10)))
    train = get_dataloader(batch_size=batch_size, per_class=6000, train=True, **kw)
    test = get_dataloader(batch_size=512, per_class=1000, train=False, **kw)
    return train, test


def _data_root_patch():
    """data.py télécharge dans ./data : on se place dans PartieC pour garder les données ici."""
    os.makedirs(DATA_ROOT, exist_ok=True)
    os.chdir(HERE)


@torch.no_grad()
def accuracy(clf, loader, device):
    clf.eval()
    ok = n = 0
    for x, y in loader:
        ok += (clf(x.to(device)).argmax(1).cpu() == y).sum().item()
        n += len(y)
    return ok / n


def main(args):
    _data_root_patch()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test = loaders()
    print(f"train: {len(train.dataset)} images | test: {len(test.dataset)} images | device: {device}")

    clf = FashionCNN().to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    hist = []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        clf.train()
        tot = n = 0
        for x, y in train:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(clf(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        acc = accuracy(clf, test, device)
        hist.append(dict(epoch=ep, train_loss=round(tot / n, 4), test_acc=round(acc, 4)))
        print(hist[-1], f"{time.time() - t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(CLF_PATH), exist_ok=True)
    torch.save(dict(state_dict=clf.state_dict(), history=hist), CLF_PATH)
    with open(os.path.join(os.path.dirname(CLF_PATH), "classifier_history.json"), "w") as f:
        json.dump(dict(epochs=args.epochs, history=hist, train_time_s=round(time.time() - t0, 1)), f, indent=2)
    print("Classifieur sauvegardé :", CLF_PATH, "| précision test finale :", hist[-1]["test_acc"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
