# ajout du bruit et du processus forward pour le modèle de diffusion 
import torch


class Diffusion:
    """Schedule de bruit + processus forward (partagé avec B et C)."""

    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.T = T
        self.device = device

        self.betas = torch.linspace(beta_start, beta_end, T, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

    def q_sample(self, x0, t, noise=None):
        """Ajoute du bruit à x0 jusqu'à l'étape t (t: tensor [B] d'entiers dans 0..T-1)."""
        if noise is None:
            noise = torch.randn_like(x0)
        a = self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)
        b = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)
        return a * x0 + b * noise, noise

    def sample_timesteps(self, n):
        return torch.randint(0, self.T, (n,), device=self.device)
