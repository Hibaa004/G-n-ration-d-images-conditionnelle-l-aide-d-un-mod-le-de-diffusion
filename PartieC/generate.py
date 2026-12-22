"""Troisième phase — Génération des échantillons d'évaluation.

Pour chaque configuration (sampler, nombre de pas, guidance w), génère
`per_class` images par classe à partir du MÊME bruit initial x_T, mesure le
temps de génération et sauvegarde le tout dans samples/<sampler>_<pas>_w<w>.pt.
Les métriques sont calculées ensuite par evaluate.py (séparation génération /
évaluation : le chronométrage n'est pas perturbé par le calcul des métriques).

Une configuration déjà présente sur disque est sautée (reprise possible).
"""
import os
import time
import argparse
import torch

from guidance import load_model, SAMPLERS, nfe_per_step, DEFAULT_CKPT

HERE = os.path.dirname(os.path.abspath(__file__))

# Plan d'expériences
#  1) influence de la guidance : DDIM 50 pas (réglage recommandé pour l'évaluation), w = 0..7
#  2) samplers x nombre de pas, sans guidance (w = 1) et avec guidance (w = 3)
#  3) référence de qualité : DDPM 1000 pas, w = 1
GUIDANCE_SWEEP = [("DDIM", 50, w) for w in (0, 1, 2, 3, 5, 7)]
SAMPLER_GRID = [(s, n, w) for w in (1, 3) for s, steps in (("DDIM", (10, 20)), ("DDPM", (10, 20, 50)))
                for n in steps]
REFERENCE = [("DDPM", 1000, 1)]
PLAN = GUIDANCE_SWEEP + SAMPLER_GRID + REFERENCE


def fmt_w(w):
    return f"{w:g}"


def sample_path(out, sampler, steps, w):
    return os.path.join(out, f"{sampler}_{steps}_w{fmt_w(w)}.pt")


def main(args):
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, diff, cfg = load_model(args.ckpt, device)
    K = cfg["num_classes"]
    y = torch.arange(K, device=device).repeat_interleave(args.per_class)
    g = torch.Generator().manual_seed(args.seed)
    x_T = torch.randn(len(y), 1, 28, 28, generator=g).to(device)   # même bruit initial partout

    with torch.no_grad():  # warm-up, exclu des mesures
        model(x_T[:8], torch.zeros(8, dtype=torch.long, device=device), y[:8])

    plan = PLAN if not args.only else [p for p in PLAN if f"{p[0]}_{p[1]}_w{fmt_w(p[2])}" in args.only]
    for sampler, steps, w in plan:
        path = sample_path(args.out, sampler, steps, w)
        if os.path.exists(path):
            print("déjà fait :", path, flush=True)
            continue
        torch.manual_seed(args.seed + 1)  # même bruit stochastique pour DDPM
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        x = SAMPLERS[sampler](model, diff, y, steps, x_T, w=w)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        meta = dict(sampler=sampler, steps=steps, w=w, n_images=len(y), time_s=round(dt, 2),
                    ms_per_image=round(1000 * dt / len(y), 2), nfe=steps * nfe_per_step(w),
                    device=device, threads=torch.get_num_threads(), seed=args.seed)
        torch.save(dict(x=x.cpu(), y=y.cpu(), meta=meta), path)
        print(meta, flush=True)
    print("Terminé.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--per_class", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=os.path.join(HERE, "samples"))
    p.add_argument("--only", nargs="*", help="sous-ensemble du plan, ex. DDIM_50_w3")
    main(p.parse_args())
