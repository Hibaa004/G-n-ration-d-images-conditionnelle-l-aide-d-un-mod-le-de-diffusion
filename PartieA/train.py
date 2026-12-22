# entraîne le réseau et sauvegarde le modèle
import os, json, time, copy, argparse
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import get_dataloader, CLASSES_KEEP
from diffusion import Diffusion
from model import UNet


@torch.no_grad()
def update_ema(ema_model, model, decay):
    for pe, p in zip(ema_model.parameters(), model.parameters()):
        pe.mul_(decay).add_(p.detach(), alpha=1 - decay)


def save_ckpt(path, model, ema, config, history, epoch):
    torch.save({
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "config": config,
        "history": history,
        "epoch": epoch,
    }, path)


def plot_losses(history, path):
    plt.figure(figsize=(6, 4))
    plt.plot(history["epoch"], history["loss"], marker="o", markersize=3)
    plt.xlabel("epoch")
    plt.ylabel("MSE (bruit)")
    plt.yscale("log")
    plt.title("Courbe de perte")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main(args):
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    classes = CLASSES_KEEP if args.nclasses == 5 else list(range(10))
    num_classes = len(classes)

    config = dict(T=args.T, base=args.base, cond_dim=args.cond_dim,
                  num_classes=num_classes, p_uncond=args.p_uncond,
                  classes=classes)

    loader = get_dataloader(batch_size=args.batch_size, per_class=args.per_class,
                            classes=classes)
    diff = Diffusion(T=args.T, device=device)
    model = UNet(base=args.base, num_classes=num_classes,
                 cond_dim=args.cond_dim, p_uncond=args.p_uncond).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | params: {n_params/1e6:.2f} M | classes: {num_classes} | "
          f"images: {len(loader.dataset)} | batch: {args.batch_size}")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history = {"epoch": [], "loss": []}
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n = 0.0, 0
        for x0, y in loader:
            x0, y = x0.to(device), y.to(device)
            t = diff.sample_timesteps(x0.shape[0])
            xt, noise = diff.q_sample(x0, t)

            pred = model(xt, t, y)
            loss = F.mse_loss(pred, noise)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema(ema, model, args.ema_decay)

            running += loss.item() * x0.shape[0]
            n += x0.shape[0]

        avg = running / n
        history["epoch"].append(epoch)
        history["loss"].append(avg)

        msg = f"epoch {epoch:3d}/{args.epochs} | loss {avg:.4f} | {time.time()-t0:6.0f}s"
        if device == "cuda":
            msg += f" | GPU max {torch.cuda.max_memory_allocated()/1e6:.0f} MB"
        print(msg, flush=True)

        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_ckpt(os.path.join(args.out, f"ckpt_epoch{epoch}.pt"),
                      model, ema, config, history, epoch)
            save_ckpt(os.path.join(args.out, "last.pt"),
                      model, ema, config, history, epoch)

    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(history, f)
    plot_losses(history, os.path.join(args.out, "loss_curve.png"))
    print("Terminé. Fichiers dans:", args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--per_class", type=int, default=4000)
    p.add_argument("--nclasses", type=int, default=5, choices=[5, 10])
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--base", type=int, default=64)
    p.add_argument("--cond_dim", type=int, default=128)
    p.add_argument("--p_uncond", type=float, default=0.1)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--out", type=str, default="checkpoints")
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
