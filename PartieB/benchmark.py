"""Partie B — Benchmark DDPM vs DDIM pour 5/10/20/50/100/1000 pas.

Produit dans results/ : grilles d'images, figures de comparaison,
courbes temps/qualité et un tableau results.csv / results.json.
"""
import os, json, csv, time, argparse
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sampling import load_model, ddpm_sample, ddim_sample, PARTIE_A

# Copie de data.ALL_NAMES (A) : importer data.py exigerait torchvision, inutile ici
ALL_NAMES = ["T-shirt", "Pantalon", "Pull", "Robe", "Manteau",
             "Sandale", "Chemise", "Sneaker", "Sac", "Bottine"]


def class_names(cfg):
    return [ALL_NAMES[c] for c in cfg.get("classes", [0, 1, 3, 7, 8])]

SAMPLERS = {"DDPM": ddpm_sample, "DDIM": ddim_sample}
COLORS = {"DDPM": "#257de0", "DDIM": "#f47230"}  # palette validée (dataviz)


def to_grid(x, nrow, pad=2):
    """[N,1,28,28] dans [-1,1] -> image 2D (lignes = nrow groupes)."""
    x = (x.clamp(-1, 1) + 1) / 2
    n, _, h, w = x.shape
    ncol = n // nrow
    x = torch.nn.functional.pad(x, (pad, pad, pad, pad), value=1.0)
    x = x.view(nrow, ncol, h + 2 * pad, w + 2 * pad).permute(0, 2, 1, 3)
    return x.reshape(nrow * (h + 2 * pad), ncol * (w + 2 * pad)).cpu().numpy()


def total_variation(x):
    """TV moyenne par image (pixels dans [0,1]) : proxy du bruit résiduel."""
    x = (x + 1) / 2
    tv = (x[..., 1:, :] - x[..., :-1, :]).abs().sum((1, 2, 3)) + \
         (x[..., :, 1:] - x[..., :, :-1]).abs().sum((1, 2, 3))
    return tv.mean().item()


def main(args):
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, diff, cfg = load_model(args.ckpt, device)
    K, n = cfg["num_classes"], args.per_class
    names = class_names(cfg)

    y = torch.arange(K, device=device).repeat_interleave(n)
    g = torch.Generator().manual_seed(args.seed)
    x_T = torch.randn(len(y), 1, 28, 28, generator=g).to(device)  # même bruit initial pour tous

    with torch.no_grad():  # warm-up (exclu des mesures)
        model(x_T, torch.zeros(len(y), dtype=torch.long, device=device), y)

    samples, rows = {}, []
    for name, fn in SAMPLERS.items():
        for s in args.steps:
            times = []
            for _ in range(args.repeat if s <= 100 else 1):  # min de plusieurs mesures : moins sensible à la charge machine
                torch.manual_seed(args.seed + 1)  # même bruit stochastique pour DDPM
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                x = fn(model, diff, y, s, x_T)
                if device == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            dt = min(times)
            samples[(name, s)] = x.cpu()
            plt.imsave(os.path.join(args.out, f"grid_{name}_{s}.png"), to_grid(x, K), cmap="gray")
            rows.append(dict(sampler=name, steps=s, time_s=round(dt, 3),
                             ms_per_image=round(1000 * dt / len(y), 2),
                             nfe=s, tv=round(total_variation(x.cpu()), 3)))
            print(rows[-1], flush=True)

    # Écart à la référence 1000 pas (même x_T), en pixels [0,1] : n'a de sens que pour
    # DDIM, déterministe ; DDPM injecte un bruit différent à chaque budget.
    ref = samples[("DDIM", max(args.steps))]
    for r in rows:
        if r["sampler"] == "DDIM":
            cur = samples[("DDIM", r["steps"])]
            r["rmse_vs_1000"] = round((((cur - ref) / 2) ** 2).mean().sqrt().item(), 4)
    save_tables(rows, args.out, dict(device=device, n_images=len(y), checkpoint=args.ckpt))

    # Figure de comparaison : lignes = budgets, colonnes = 1 image par classe
    first = torch.arange(K) * n
    for name in SAMPLERS:
        fig, axes = plt.subplots(len(args.steps), 1, figsize=(K * 0.75, len(args.steps) * 0.95))
        for ax, s in zip(axes, args.steps):
            ax.imshow(to_grid(samples[(name, s)][first], 1), cmap="gray")
            t = next(r["time_s"] for r in rows if r["sampler"] == name and r["steps"] == s)
            ax.set_ylabel(f"{s} pas\n{t:.1f} s", rotation=0, ha="right", va="center", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[0].set_title(name + "  —  " + " · ".join(names), fontsize=7)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, f"compare_{name}.png"), dpi=200)
        plt.close()

    plot_curves(rows, args.out, len(y))
    print("Terminé. Résultats dans", args.out)


def save_tables(rows, out, meta):
    """Ajoute les champs dérivés puis écrit results.json et results.csv."""
    t_ref = next(q["time_s"] for q in rows if q["sampler"] == "DDPM" and q["steps"] == max(q["steps"] for q in rows))
    for r in rows:
        r.setdefault("rmse_vs_1000", None)
        r["s_per_step"] = round(r["time_s"] / r["steps"], 3)
        r["speedup_vs_ddpm1000"] = round(t_ref / r["time_s"], 1)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(dict(meta, rows=rows), f, indent=2)
    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)


def plot_curves(rows, out, n_images):
    """Un graphique par mesure, un seul axe y ; seules les séries pertinentes sont tracées."""
    steps = sorted({r["steps"] for r in rows})
    for key, ylabel, fname, logy, samplers in [
        ("time_s", f"temps de génération (s, {n_images} images)", "time_vs_steps.png", True, SAMPLERS),
        ("rmse_vs_1000", "DDIM : RMSE vs résultat à 1000 pas", "rmse_vs_steps.png", False, ["DDIM"]),
        ("tv", "variation totale moyenne", "tv_vs_steps.png", False, SAMPLERS),
    ]:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        for name in samplers:
            rs = [r for r in rows if r["sampler"] == name and r[key] is not None]
            if key == "rmse_vs_1000":
                rs = [r for r in rs if r["steps"] < max(steps)]  # la référence vaut 0 par définition
            ax.plot([r["steps"] for r in rs], [r[key] for r in rs], marker="o", markersize=5,
                    lw=2, color=COLORS[name], label=name)
        ax.set_xscale("log"); ax.set_yscale("log" if logy else "linear")
        ax.set_xticks(steps); ax.set_xticklabels(steps)
        ax.set_xlabel("nombre de pas"); ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, color="#e7e7e7")
        if len(samplers) > 1:
            ax.legend(frameon=False, fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        plt.tight_layout(); plt.savefig(os.path.join(out, fname), dpi=200); plt.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.join(PARTIE_A, "checkpoints_full", "last.pt"))
    p.add_argument("--steps", type=int, nargs="+", default=[5, 10, 20, 50, 100, 1000])
    p.add_argument("--per_class", type=int, default=4)
    p.add_argument("--out", default="results")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeat", type=int, default=3, help="répétitions du chronométrage (budgets <= 100 pas)")
    p.add_argument("--replot", action="store_true", help="refait tableaux et courbes depuis results.json, sans sampling")
    a = p.parse_args()
    if a.replot:
        with open(os.path.join(a.out, "results.json")) as f:
            res = json.load(f)
        rows = res.pop("rows")
        for r in rows:  # anciens résultats : RMSE DDPM sans signification
            if r["sampler"] == "DDPM":
                r["rmse_vs_1000"] = None
        save_tables(rows, a.out, res)
        plot_curves(rows, a.out, res["n_images"])
    else:
        main(a)
