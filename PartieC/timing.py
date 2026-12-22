"""Troisième phase — Chronométrage des configurations (sampler, pas, guidance w).

Même méthode que benchmark.py (deuxième phase) : 100 images (10 par classe), un
passage de chauffe, puis le MINIMUM de plusieurs répétitions, ce qui rend la mesure
moins sensible à la charge de la machine. Les temps sont donc mesurés à part de la
génération des 500 images d'évaluation (generate.py).

Écrit results/timing.csv et results/timing.json.
"""
import os
import csv
import json
import time
import argparse
import torch

from guidance import load_model, SAMPLERS, nfe_per_step, DEFAULT_CKPT
from generate import PLAN

HERE = os.path.dirname(os.path.abspath(__file__))


def main(args):
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, diff, cfg = load_model(args.ckpt, device)
    y = torch.arange(cfg["num_classes"], device=device).repeat_interleave(args.per_class)
    x_T = torch.randn(len(y), 1, 28, 28, generator=torch.Generator().manual_seed(0)).to(device)
    SAMPLERS["DDIM"](model, diff, y, 5, x_T, w=3)  # chauffe

    rows = []
    for sampler, steps, w in PLAN:
        reps = args.repeat if steps <= 100 else args.repeat_long
        times = []
        for _ in range(reps):
            torch.manual_seed(1)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            SAMPLERS[sampler](model, diff, y, steps, x_T, w=w)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        dt = min(times)
        nfe = steps * nfe_per_step(w)
        rows.append(dict(sampler=sampler, steps=steps, w=w, nfe=nfe, n_images=len(y), repeats=reps,
                         time_s=round(dt, 3), ms_per_image=round(1000 * dt / len(y), 2),
                         ms_per_nfe_100img=round(1000 * dt / nfe, 1),
                         all_times_s=[round(t, 3) for t in times]))
        print(rows[-1], flush=True)

    meta = dict(device=device, threads=torch.get_num_threads(), torch=torch.__version__,
                cpu=os.environ.get("PROCESSOR_IDENTIFIER", ""))
    with open(os.path.join(args.out, "timing.json"), "w") as f:
        json.dump(dict(meta, rows=rows), f, indent=2)
    with open(os.path.join(args.out, "timing.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "all_times_s"], extrasaction="ignore")
        wr.writeheader(); wr.writerows(rows)
    print("Terminé.", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--per_class", type=int, default=10)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--repeat_long", type=int, default=2)
    p.add_argument("--out", default=os.path.join(HERE, "results"))
    main(p.parse_args())
