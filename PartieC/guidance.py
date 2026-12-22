"""Troisième phase — Classifier-Free Guidance (CFG) sur les samplers DDPM / DDIM.

Réutilise sans les copier :
  - model.py / diffusion.py (première phase) ;
  - sampling.py (deuxième phase) : load_model, timesteps.

Guidance (Ho & Salimans, 2022) :
    eps = eps_u + w * (eps_c - eps_u)
  avec eps_c = model(x, t, y)    (prédiction conditionnelle)
       eps_u = model(x, t, None) (prédiction inconditionnelle, classe « nulle »)
  w = 1 : modèle conditionnel sans guidance (identique aux samplers d'origine)
  w = 0 : génération inconditionnelle
  w > 1 : guidance renforcée
"""
import os
import sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _first_existing(*cands):
    for c in cands:
        if os.path.isdir(c):
            return c
    raise FileNotFoundError("Dossier introuvable parmi : " + ", ".join(cands))


# Accepte l'arborescence décrite dans la passation (PartieA/, PartieB/) ou celle du dépôt actuel
PARTIE_A = _first_existing(os.path.join(ROOT, "PartieA"),
                           os.path.join(ROOT, "Diffusion_FashionMNIST_PartieA_Pour_BC"))
PARTIE_B = _first_existing(os.path.join(ROOT, "PartieB", "PartieB"), os.path.join(ROOT, "PartieB"))
for p in (PARTIE_B, PARTIE_A):
    if p not in sys.path:
        sys.path.insert(0, p)

from sampling import load_model, timesteps  # noqa: E402,F401  (deuxième phase)

DEFAULT_CKPT = os.path.join(PARTIE_A, "checkpoints_full", "last.pt")
ALL_NAMES = ["T-shirt", "Pantalon", "Pull", "Robe", "Manteau",
             "Sandale", "Chemise", "Sneaker", "Sac", "Bottine"]


def predict_eps(model, x, t, y, w=1.0):
    """Prédiction du bruit guidée. Pour w ∉ {0, 1}, un seul appel au réseau
    sur un lot doublé [conditionnel ; inconditionnel] (GroupNorm est par image,
    donc le résultat est le même qu'avec deux appels séparés)."""
    tb = t.repeat(x.shape[0]).to(x.device)
    if w == 1:
        return model(x, tb, y)
    if w == 0:
        return model(x, tb, None)
    null = torch.full_like(y, model.num_classes)
    eps_c, eps_u = model(torch.cat([x, x]), torch.cat([tb, tb]), torch.cat([y, null])).chunk(2)
    return eps_u + w * (eps_c - eps_u)


def nfe_per_step(w):
    """Nombre d'évaluations du réseau par image et par pas."""
    return 1 if w in (0, 1) else 2


def _predict_x0(model, x, t, y, ab_t, w):
    eps = predict_eps(model, x, t, y, w)
    x0 = ((x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-1, 1)
    # Comme dans sampling.py : bruit recalculé à partir du x0 borné (à ne pas retirer)
    eps = (x - ab_t.sqrt() * x0) / (1 - ab_t).sqrt()
    return x0, eps


@torch.no_grad()
def ddpm_sample(model, diff, y, steps=1000, x=None, w=1.0, callback=None):
    """DDPM ancestral de sampling.py, avec guidance w.
    callback(i, t, x, x0) optionnel : appelé après chaque pas (démonstration pas à pas)."""
    ts = timesteps(diff.T, steps)
    x = torch.randn(len(y), 1, 28, 28, device=diff.device) if x is None else x.clone()
    one = torch.tensor(1.0, device=diff.device)
    for i, t in enumerate(ts):
        ab_t = diff.alpha_bars[t]
        ab_prev = diff.alpha_bars[ts[i + 1]] if i + 1 < len(ts) else one
        beta = 1 - ab_t / ab_prev
        x0, _ = _predict_x0(model, x, t, y, ab_t, w)
        mean = (ab_prev.sqrt() * beta * x0 + (1 - beta).sqrt() * (1 - ab_prev) * x) / (1 - ab_t)
        if i + 1 < len(ts):
            var = beta * (1 - ab_prev) / (1 - ab_t)
            x = mean + var.sqrt() * torch.randn_like(x)
        else:
            x = mean
        if callback is not None:
            callback(i, int(t), x, x0)
    return x.clamp(-1, 1)


@torch.no_grad()
def ddim_sample(model, diff, y, steps=50, x=None, w=1.0, callback=None):
    """DDIM déterministe (eta = 0) de sampling.py, avec guidance w.
    callback(i, t, x, x0) optionnel : appelé après chaque pas (démonstration pas à pas)."""
    ts = timesteps(diff.T, steps)
    x = torch.randn(len(y), 1, 28, 28, device=diff.device) if x is None else x.clone()
    one = torch.tensor(1.0, device=diff.device)
    for i, t in enumerate(ts):
        ab_t = diff.alpha_bars[t]
        ab_prev = diff.alpha_bars[ts[i + 1]] if i + 1 < len(ts) else one
        x0, eps = _predict_x0(model, x, t, y, ab_t, w)
        x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        if callback is not None:
            callback(i, int(t), x, x0)
    return x.clamp(-1, 1)


SAMPLERS = {"DDPM": ddpm_sample, "DDIM": ddim_sample}


def to_grid(x, nrow, pad=2):
    """[N,1,28,28] dans [-1,1] -> image 2D numpy (nrow lignes), comme benchmark.py."""
    x = (x.clamp(-1, 1) + 1) / 2
    n, _, h, w = x.shape
    ncol = n // nrow
    x = torch.nn.functional.pad(x, (pad, pad, pad, pad), value=1.0)
    x = x.view(nrow, ncol, h + 2 * pad, w + 2 * pad).permute(0, 2, 1, 3)
    return x.reshape(nrow * (h + 2 * pad), ncol * (w + 2 * pad)).cpu().numpy()


if __name__ == "__main__":
    # Auto-vérification : w = 1 doit reproduire exactement les samplers de la deuxième phase,
    # et le lot doublé doit donner la même chose que deux appels séparés.
    import sampling as B

    model, diff, cfg = load_model(DEFAULT_CKPT)
    y = torch.arange(cfg["num_classes"])
    xT = torch.randn(len(y), 1, 28, 28)

    assert torch.equal(ddim_sample(model, diff, y, 10, xT, w=1), B.ddim_sample(model, diff, y, 10, xT))
    torch.manual_seed(1); a = ddpm_sample(model, diff, y, 10, xT, w=1)
    torch.manual_seed(1); b = B.ddpm_sample(model, diff, y, 10, xT)
    assert torch.equal(a, b)

    with torch.no_grad():
        t = torch.tensor(500)
        tb = t.repeat(len(y))
        ref = model(xT, tb, None) + 3 * (model(xT, tb, y) - model(xT, tb, None))
        assert torch.allclose(predict_eps(model, xT, t, y, 3.0), ref, atol=1e-4)

    g = ddim_sample(model, diff, y, 10, xT, w=3)
    assert g.shape == (len(y), 1, 28, 28) and g.min() >= -1 and g.max() <= 1
    print("OK")
