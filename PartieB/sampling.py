"""Partie B — Samplers DDPM et DDIM pour le modèle entraîné par A."""
import os
import sys
import torch

# Réutilise le code de A (model.py, diffusion.py) sans le copier
PARTIE_A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PartieA")
sys.path.insert(0, PARTIE_A)
from model import UNet          # noqa: E402
from diffusion import Diffusion  # noqa: E402


def load_model(ckpt_path, device="cpu"):
    """Charge le checkpoint de A et renvoie (modèle EMA, Diffusion, config)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = UNet(base=cfg["base"], num_classes=cfg["num_classes"],
                 cond_dim=cfg["cond_dim"], p_uncond=cfg["p_uncond"]).to(device)
    model.load_state_dict(ckpt["ema"])  # poids EMA : sampling plus stable
    model.eval()
    return model, Diffusion(T=cfg["T"], device=device), cfg


def timesteps(T, steps):
    """Sous-séquence décroissante et uniforme de {T-1, ..., 0} de longueur `steps`."""
    return torch.linspace(T - 1, 0, steps).round().long()


def _predict_x0(model, x, t, y, ab_t):
    eps = model(x, t.repeat(x.shape[0]).to(x.device), y)
    x0 = ((x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-1, 1)
    # bruit recalculé à partir du x0 borné : sans cela DDIM à 1000 pas dérive (taches blanches)
    eps = (x - ab_t.sqrt() * x0) / (1 - ab_t).sqrt()
    return x0, eps


@torch.no_grad()
def ddpm_sample(model, diff, y, steps=1000, x=None):
    """DDPM ancestral (Ho et al., 2020). Pour steps < T, le schedule est
    ré-espacé : beta'_i = 1 - abar(t_i) / abar(t_{i-1}) (Nichol & Dhariwal, 2021).
    Avec steps = T on retrouve exactement l'algorithme DDPM original."""
    ts = timesteps(diff.T, steps)
    x = torch.randn(len(y), 1, 28, 28, device=diff.device) if x is None else x.clone()
    one = torch.tensor(1.0, device=diff.device)
    for i, t in enumerate(ts):
        ab_t = diff.alpha_bars[t]
        ab_prev = diff.alpha_bars[ts[i + 1]] if i + 1 < len(ts) else one
        beta = 1 - ab_t / ab_prev
        x0, _ = _predict_x0(model, x, t, y, ab_t)
        # moyenne de la loi a posteriori q(x_prev | x_t, x0)
        mean = (ab_prev.sqrt() * beta * x0 + (1 - beta).sqrt() * (1 - ab_prev) * x) / (1 - ab_t)
        if i + 1 < len(ts):
            var = beta * (1 - ab_prev) / (1 - ab_t)   # variance a posteriori (beta tilde)
            x = mean + var.sqrt() * torch.randn_like(x)
        else:
            x = mean
    return x.clamp(-1, 1)


@torch.no_grad()
def ddim_sample(model, diff, y, steps=50, x=None):
    """DDIM déterministe, eta = 0 (Song et al., 2021) : même modèle, sans
    réentraînement, mais on saute des pas et on n'injecte aucun bruit."""
    ts = timesteps(diff.T, steps)
    x = torch.randn(len(y), 1, 28, 28, device=diff.device) if x is None else x.clone()
    one = torch.tensor(1.0, device=diff.device)
    for i, t in enumerate(ts):
        ab_t = diff.alpha_bars[t]
        ab_prev = diff.alpha_bars[ts[i + 1]] if i + 1 < len(ts) else one
        x0, eps = _predict_x0(model, x, t, y, ab_t)
        x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
    return x.clamp(-1, 1)


if __name__ == "__main__":
    # Auto-vérification rapide : formes, bornes, déterminisme de DDIM
    ckpt = os.path.join(PARTIE_A, "checkpoints_full", "last.pt")
    model, diff, cfg = load_model(ckpt)
    assert timesteps(1000, 1000).tolist() == list(range(999, -1, -1))
    assert timesteps(1000, 5).tolist()[0] == 999 and timesteps(1000, 5).tolist()[-1] == 0
    y = torch.arange(cfg["num_classes"])
    xT = torch.randn(len(y), 1, 28, 28)
    a, b = ddim_sample(model, diff, y, 10, xT), ddim_sample(model, diff, y, 10, xT)
    assert a.shape == (len(y), 1, 28, 28) and torch.equal(a, b)
    c = ddpm_sample(model, diff, y, 10, xT)
    assert c.min() >= -1 and c.max() <= 1
    print("OK")
