#definir les blocs résiduels et le modèle UNet pour le modèle de diffusion
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    """Embedding sinusoïdal de t. t: [B] -> [B, dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.cond_proj = nn.Linear(cond_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, cond):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.cond_proj(F.silu(cond))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, in_ch=1, base=64, num_classes=5, cond_dim=128, p_uncond=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.p_uncond = p_uncond
        self.cond_dim = cond_dim

        self.time_mlp = nn.Sequential(
            nn.Linear(cond_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim)
        )
        # +1 : dernière entrée = classe "nulle" (inconditionnel)
        self.class_emb = nn.Embedding(num_classes + 1, cond_dim)

        self.inc = nn.Conv2d(in_ch, base, 3, padding=1)

        # Encodeur
        self.down1 = ResBlock(base, base, cond_dim)            # 28x28
        self.pool1 = nn.Conv2d(base, base * 2, 3, stride=2, padding=1)   # -> 14x14
        self.down2 = ResBlock(base * 2, base * 2, cond_dim)
        self.pool2 = nn.Conv2d(base * 2, base * 2, 3, stride=2, padding=1)  # -> 7x7

        # Goulot
        self.mid1 = ResBlock(base * 2, base * 2, cond_dim)
        self.mid2 = ResBlock(base * 2, base * 2, cond_dim)

        # Décodeur
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")           # -> 14x14
        self.dec2 = ResBlock(base * 4, base * 2, cond_dim)               # concat skip
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")           # -> 28x28
        self.dec1 = ResBlock(base * 3, base, cond_dim)                   # concat skip

        self.out_norm = nn.GroupNorm(8, base)
        self.out = nn.Conv2d(base, in_ch, 3, padding=1)

    def forward(self, x, t, y=None):
        B = x.shape[0]

        # Gestion de la classe : None => classe nulle ; en train => dropout de classe
        if y is None:
            y = torch.full((B,), self.num_classes, device=x.device, dtype=torch.long)
        elif self.training:
            drop = torch.rand(B, device=x.device) < self.p_uncond
            y = torch.where(drop, torch.full_like(y, self.num_classes), y)

        cond = self.time_mlp(timestep_embedding(t, self.cond_dim)) + self.class_emb(y)

        h0 = self.inc(x)
        s1 = self.down1(h0, cond)                      # [B, 64, 28, 28]
        s2 = self.down2(self.pool1(s1), cond)          # [B, 128, 14, 14]
        m = self.pool2(s2)                             # [B, 128, 7, 7]
        m = self.mid2(self.mid1(m, cond), cond)

        u = self.dec2(torch.cat([self.up2(m), s2], dim=1), cond)   # [B, 128, 14, 14]
        u = self.dec1(torch.cat([self.up1(u), s1], dim=1), cond)   # [B, 64, 28, 28]

        return self.out(F.silu(self.out_norm(u)))
