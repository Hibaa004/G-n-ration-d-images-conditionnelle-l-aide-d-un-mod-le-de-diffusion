"""Troisième phase — Évaluation quantitative des échantillons générés.

Pour chaque fichier samples/*.pt (produit par generate.py) :
  - précision : part des images que le classifieur Fashion-MNIST attribue à la classe demandée
    (conformité à la classe), globale et par classe ;
  - FID et KID dans l'espace Inception-v3 (caractéristiques 2048-d de torchmetrics / torch-fidelity),
    référence = les 10 000 images du jeu de test ;
  - FID « Fashion » : même distance de Fréchet, dans l'espace des caractéristiques (128-d)
    du classifieur Fashion-MNIST, plus adapté à des images 28x28 en niveaux de gris ;
  - diversité intra-classe : distance euclidienne moyenne entre paires d'images d'une même
    classe, dans l'espace des caractéristiques du classifieur (comparée aux images réelles) ;
  - temps : repris de generate.py.

Écrit results/metrics.csv, results/metrics.json et les figures.
"""
import os
import json
import csv
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401

from guidance import ALL_NAMES, to_grid
from classifier import load_classifier, loaders, _data_root_patch

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = {"DDPM": "#257de0", "DDIM": "#f47230"}   # mêmes couleurs que les figures de la deuxième phase
INK, GRID = "#333333", "#e7e7e7"


# ---------------------------------------------------------------- caractéristiques
def to_uint8_rgb(x):
    """[-1,1], 1 canal -> uint8, 3 canaux (format attendu par l'Inception de torchmetrics)."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).repeat(1, 3, 1, 1)


class InceptionFeatures:
    """Inception-v3 de torch-fidelity (« inception-v3-compat ») : c'est l'extracteur qu'utilise
    torchmetrics (NoTrainInceptionV3 en hérite), avec les mêmes poids que le FID de référence."""
    def __init__(self):
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
        self.net = FeatureExtractorInceptionV3(name="inception-v3-compat", features_list=["2048"]).eval()

    @torch.no_grad()
    def __call__(self, x, bs=100):
        out = []
        for i in range(0, len(x), bs):
            xb = to_uint8_rgb(x[i:i + bs])
            out.append(self.net(xb)[0].reshape(len(xb), -1).double())
        return torch.cat(out)


@torch.no_grad()
def clf_outputs(clf, x, bs=500):
    feats, logits = [], []
    for i in range(0, len(x), bs):
        f = clf.features(x[i:i + bs])
        feats.append(f); logits.append(clf.head(f))
    return torch.cat(feats).double(), torch.cat(logits)


# ---------------------------------------------------------------- métriques
def frechet_distance(f1, f2):
    """FID = |mu1 - mu2|^2 + Tr(S1 + S2 - 2 (S1 S2)^(1/2))."""
    f1, f2 = f1.numpy(), f2.numpy()
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def kid(f_real, f_fake, subsets=100, subset_size=250, seed=0):
    """KID (Bińkowski et al., 2018) : MMD² non biaisé, noyau polynomial (x.y/d + 1)^3,
    moyenne et écart-type sur des sous-ensembles (même définition que torchmetrics)."""
    g = torch.Generator().manual_seed(seed)
    d = f_real.shape[1]
    m = subset_size
    vals = []
    for _ in range(subsets):
        r = f_real[torch.randperm(len(f_real), generator=g)[:m]]
        f = f_fake[torch.randperm(len(f_fake), generator=g)[:m]]
        k_rr = (r @ r.T / d + 1) ** 3
        k_ff = (f @ f.T / d + 1) ** 3
        k_rf = (r @ f.T / d + 1) ** 3
        mmd = ((k_rr.sum() - k_rr.diag().sum()) / (m * (m - 1))
               + (k_ff.sum() - k_ff.diag().sum()) / (m * (m - 1))
               - 2 * k_rf.mean())
        vals.append(mmd.item())
    return float(np.mean(vals)), float(np.std(vals))


def intra_class_diversity(feats, y, K=10):
    """Distance moyenne entre paires distinctes d'une même classe, moyennée sur les classes."""
    per = []
    for k in range(K):
        f = feats[y == k]
        dist = torch.cdist(f, f)
        n = len(f)
        per.append((dist.sum() / (n * (n - 1))).item())
    return float(np.mean(per)), per


# ---------------------------------------------------------------- référence réelle
def real_reference(clf, inception, per_class, cache):
    """Caractéristiques des 10 000 images de test (mises en cache : l'Inception sur CPU est lente)."""
    if os.path.exists(cache):
        ref = torch.load(cache)
    else:
        _data_root_patch()
        _, test = loaders()
        xs, ys = zip(*[(x, y) for x, y in test])
        x, y = torch.cat(xs), torch.cat(ys)
        f_clf, logits = clf_outputs(clf, x)
        ref = dict(inception=inception(x), clf=f_clf, y=y,
                   acc=(logits.argmax(1) == y).float().mean().item())
        torch.save(ref, cache)
    # sous-échantillon de même taille que les échantillons générés (per_class images par classe)
    y = ref["y"]
    idx = torch.cat([(y == k).nonzero(as_tuple=True)[0][:per_class] for k in range(10)])
    ref["div_subset"] = intra_class_diversity(ref["clf"][idx], y[idx])[0]
    return ref


def evaluate_file(path, ref, clf, inception):
    d = torch.load(path)
    x, y, meta = d["x"].float(), d["y"], d["meta"]
    f_clf, logits = clf_outputs(clf, x)
    pred = logits.argmax(1)
    f_inc = inception(x)
    kid_m, kid_s = kid(ref["inception"], f_inc)
    div, _ = intra_class_diversity(f_clf, y)
    per_class_acc = [(pred[y == k] == k).float().mean().item() for k in range(10)]
    row = dict(meta)
    row.update(accuracy=round((pred == y).float().mean().item(), 4),
               fid_inception=round(frechet_distance(ref["inception"], f_inc), 2),
               kid_inception_x1000=round(1000 * kid_m, 2), kid_std_x1000=round(1000 * kid_s, 2),
               fid_fashion=round(frechet_distance(ref["clf"], f_clf), 2),
               diversity=round(div, 3))
    row.update({f"acc_{ALL_NAMES[k]}": round(a, 3) for k, a in enumerate(per_class_acc)})
    return row


# ---------------------------------------------------------------- figures
def _style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=INK); ax.set_ylabel(ylabel, color=INK)
    ax.grid(alpha=0.6, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#999999")
    ax.tick_params(colors=INK, labelsize=8)


def plot_guidance(rows, ref, out):
    """Une petite figure par mesure (un seul axe y chacune), en fonction de w (DDIM 50 pas)."""
    rs = sorted([r for r in rows if r["sampler"] == "DDIM" and r["steps"] == 50], key=lambda r: r["w"])
    ws = [r["w"] for r in rs]
    panels = [("accuracy", "précision du classifieur", ref["acc"], "images réelles (test)"),
              ("fid_inception", "FID (Inception)", None, None),
              ("kid_inception_x1000", "KID × 1000 (Inception)", None, None),
              ("fid_fashion", "FID « Fashion » (classifieur)", None, None),
              ("diversity", "diversité intra-classe", ref["div_subset"], "images réelles (test)")]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 2.9))
    for ax, (key, label, ref_val, ref_lab) in zip(axes, panels):
        ax.plot(ws, [r[key] for r in rs], marker="o", markersize=5, lw=2, color=COLORS["DDIM"])
        if key == "kid_inception_x1000":
            ax.errorbar(ws, [r[key] for r in rs], yerr=[r["kid_std_x1000"] for r in rs],
                        fmt="none", ecolor=COLORS["DDIM"], elinewidth=1, capsize=2)
        if ref_val is not None:
            ax.axhline(ref_val, color="#888888", lw=1, ls="--")
            ax.text(ws[-1], ref_val, ref_lab, fontsize=7, color=INK, ha="right", va="bottom")
        ax.set_xticks(ws)
        _style(ax, "guidance w", "")
        ax.set_title(label, fontsize=9, color=INK)
    fig.suptitle("DDIM, 50 pas : influence de la guidance", fontsize=10, color=INK)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "guidance_metrics.png"), dpi=200); plt.close()


def plot_sampler_steps(rows, out):
    """Mesure vs nombre de pas, par sampler (couleur) et guidance (trait plein w=1, tirets w=3)."""
    for key, label, fname in [("fid_inception", "FID (Inception)", "fid_vs_steps.png"),
                              ("accuracy", "précision du classifieur", "accuracy_vs_steps.png"),
                              ("diversity", "diversité intra-classe", "diversity_vs_steps.png")]:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        for s in ("DDPM", "DDIM"):
            for w, ls in ((1, "-"), (3, "--")):
                rs = sorted([r for r in rows if r["sampler"] == s and r["w"] == w and r["steps"] <= 100],
                            key=lambda r: r["steps"])
                if rs:
                    ax.plot([r["steps"] for r in rs], [r[key] for r in rs], ls=ls, marker="o",
                            markersize=5, lw=2, color=COLORS[s], label=f"{s}, w = {w}")
        ref = [r for r in rows if r["sampler"] == "DDPM" and r["steps"] == 1000]
        if ref:
            ax.axhline(ref[0][key], color="#888888", lw=1, ls=":")
            ax.text(10, ref[0][key], "DDPM 1000 pas, w = 1", fontsize=7, color=INK, va="bottom")
        steps = sorted({r["steps"] for r in rows if r["steps"] <= 100})
        ax.set_xscale("log"); ax.set_xticks(steps); ax.set_xticklabels(steps); ax.minorticks_off()
        _style(ax, "nombre de pas", label)
        ax.legend(frameon=False, fontsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(out, fname), dpi=200); plt.close()


def plot_tradeoff(rows, out):
    """Compromis qualité / vitesse : FID en fonction du temps par image, toutes configurations."""
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for s in ("DDPM", "DDIM"):
        for filled in (True, False):
            rs = [r for r in rows if r["sampler"] == s and ((r["w"] == 1) == filled) and r.get("ms_per_image")]
            if not rs:
                continue
            ax.scatter([r["ms_per_image"] for r in rs], [r["fid_inception"] for r in rs], s=40,
                       color=COLORS[s] if filled else "white", edgecolor=COLORS[s], linewidth=1.5,
                       label=f"{s}, " + ("w = 1" if filled else "w ≠ 1"), zorder=3)
            for r in rs:
                ax.annotate(f"{r['steps']}p, w={r['w']:g}", (r["ms_per_image"], r["fid_inception"]),
                            fontsize=6, color=INK, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    _style(ax, "temps de génération par image (ms, échelle log)", "FID (Inception)")
    ax.legend(frameon=False, fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(out, "tradeoff_fid_time.png"), dpi=200); plt.close()


def plot_grids(sample_dir, out, n_show=8):
    """Grilles visuelles DDIM 50 pas : une ligne par classe, mêmes bruits initiaux pour chaque w."""
    files = sorted([f for f in os.listdir(sample_dir) if f.startswith("DDIM_50_w")],
                   key=lambda f: float(f[len("DDIM_50_w"):-3]))
    first = None
    for f in files:
        d = torch.load(os.path.join(sample_dir, f))
        x, y = d["x"].float(), d["y"]
        idx = torch.cat([(y == k).nonzero(as_tuple=True)[0][:n_show] for k in range(10)])
        plt.imsave(os.path.join(out, f"grid_{f[:-3]}.png"), to_grid(x[idx], 10), cmap="gray")
        first = first or []
        first.append((d["meta"]["w"], x[(y == torch.arange(10)[:, None]).float().argmax(1)]))
    if not first:
        return
    # Figure comparative : une ligne par w, une image par classe (même bruit initial dans chaque colonne)
    fig, axes = plt.subplots(len(first), 1, figsize=(7.5, 0.95 * len(first)))
    for ax, (w, x) in zip(axes, first):
        ax.imshow(to_grid(x, 1), cmap="gray")
        ax.set_ylabel(f"w = {w:g}", rotation=0, ha="right", va="center", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_title("DDIM 50 pas — " + " · ".join(ALL_NAMES), fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(out, "compare_guidance.png"), dpi=200); plt.close()

    # Diversité visuelle : 8 images de la même classe pour chaque w
    for k in (0, 3, 6):
        fig, axes = plt.subplots(len(files), 1, figsize=(5.5, 0.95 * len(files)))
        for ax, f in zip(axes, files):
            d = torch.load(os.path.join(sample_dir, f))
            x = d["x"].float()[d["y"] == k][:n_show]
            ax.imshow(to_grid(x, 1), cmap="gray")
            ax.set_ylabel(f"w = {d['meta']['w']:g}", rotation=0, ha="right", va="center", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[0].set_title(f"Classe « {ALL_NAMES[k]} » : 8 bruits initiaux différents", fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(out, f"diversity_{ALL_NAMES[k]}.png"), dpi=200); plt.close()


# ---------------------------------------------------------------- main
COLS = ["sampler", "steps", "w", "n_images", "nfe", "time_s_100img", "ms_per_image", "accuracy",
        "fid_inception", "kid_inception_x1000", "kid_std_x1000", "fid_fashion", "diversity"]


def main(args):
    os.makedirs(args.out, exist_ok=True)
    clf = load_classifier()
    inception = InceptionFeatures()
    files = sorted(f for f in os.listdir(args.samples) if f.endswith(".pt"))
    if not files:
        raise SystemExit("Aucun échantillon : lancer d'abord generate.py")
    per_class = torch.load(os.path.join(args.samples, files[0]))["meta"]["n_images"] // 10
    ref = real_reference(clf, inception, per_class, os.path.join(args.out, "real_reference.pt"))
    print(f"Référence réelle : {len(ref['y'])} images de test | précision du classifieur : {ref['acc']:.4f} "
          f"| diversité réelle ({per_class}/classe) : {ref['div_subset']:.3f}", flush=True)

    # Contrôle de cohérence : FID entre deux moitiés du jeu de test (plancher dû à l'échantillonnage)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(ref["y"]), generator=g)
    half_a, half_b = perm[:5000], perm[5000:10000]
    small = perm[:per_class * 10]
    floors = dict(fid_inception_test_halves=round(frechet_distance(ref["inception"][half_a], ref["inception"][half_b]), 2),
                  fid_inception_test_subset=round(frechet_distance(ref["inception"][perm[per_class * 10:]], ref["inception"][small]), 2),
                  kid_inception_x1000_test_subset=round(1000 * kid(ref["inception"][perm[per_class * 10:]], ref["inception"][small])[0], 2),
                  fid_fashion_test_subset=round(frechet_distance(ref["clf"][perm[per_class * 10:]], ref["clf"][small]), 2))
    print("Planchers (images réelles vs réelles) :", floors, flush=True)

    rows = []
    for f in files:
        rows.append(evaluate_file(os.path.join(args.samples, f), ref, clf, inception))
        print({k: rows[-1].get(k) for k in COLS}, flush=True)
    rows.sort(key=lambda r: (r["sampler"] != "DDIM", r["steps"], r["w"]))

    # Temps : ceux du benchmark dédié (timing.py, 100 images, minimum de plusieurs répétitions)
    # remplacent ceux mesurés pendant la génération (gardés sous gen_time_s, à titre indicatif).
    tpath = os.path.join(args.out, "timing.json")
    if os.path.exists(tpath):
        with open(tpath) as fh:
            tim = {(t["sampler"], t["steps"], t["w"]): t for t in json.load(fh)["rows"]}
        for r in rows:
            r["gen_time_s"] = r.pop("time_s"); r.pop("ms_per_image")
            t = tim.get((r["sampler"], r["steps"], r["w"]))
            r["time_s_100img"] = t["time_s"] if t else None
            r["ms_per_image"] = t["ms_per_image"] if t else None
        rows = [r for r in rows if r["ms_per_image"] is not None] + [r for r in rows if r["ms_per_image"] is None]

    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(real=dict(n=len(ref["y"]), classifier_acc=round(ref["acc"], 4),
                                 diversity_subset=round(ref["div_subset"], 3), floors=floors),
                       rows=rows), fh, indent=2, ensure_ascii=False)
    keys = COLS + [k for k in rows[0] if k.startswith("acc_")]
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        wr.writeheader(); wr.writerows(rows)

    plot_guidance(rows, ref, args.out)
    plot_sampler_steps(rows, args.out)
    plot_tradeoff(rows, args.out)
    plot_grids(args.samples, args.out)
    print("Terminé. Résultats dans", args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--samples", default=os.path.join(HERE, "samples"))
    p.add_argument("--out", default=os.path.join(HERE, "results"))
    main(p.parse_args())
