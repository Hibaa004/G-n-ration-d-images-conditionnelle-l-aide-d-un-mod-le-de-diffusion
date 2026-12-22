"""Troisième phase — Démonstration interactive (Gradio).

Onglet « Génération » : choisir une classe, un sampler, un nombre de pas et la guidance w ;
l'application affiche les images générées et le temps de génération mesuré.

Onglet « Débruitage pas à pas » : anime la génération, du bruit pur à l'image finale.
À chaque pas, on voit l'image en cours x_t et la prédiction de l'image finale x̂0 faite par
le réseau ; une frise résume ensuite quelques étapes clés.

Lancement :  python app.py            (http://127.0.0.1:7860)
             python app.py --share    (lien public temporaire, utile sur Colab)
"""
import argparse
import time
import numpy as np
import torch
import gradio as gr

from guidance import load_model, SAMPLERS, ALL_NAMES, DEFAULT_CKPT, nfe_per_step, to_grid

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL, DIFF, CFG = load_model(DEFAULT_CKPT, DEVICE)
NAMES = [ALL_NAMES[c] for c in CFG["classes"]]
STEP_CHOICES = [5, 10, 20, 50, 100, 1000]
TRACE_STEP_CHOICES = [5, 10, 20, 50, 100]   # 1000 pas : trop long pour une animation sur CPU
MAX_FRAMES = 50                             # nombre maximal d'images de l'animation
N_SNAPSHOTS = 8                             # colonnes de la frise récapitulative


def _sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def _upscale(grid, k=4):
    return np.kron((grid * 255).astype(np.uint8), np.ones((k, k), dtype=np.uint8))


def _initial_noise(n_images, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n_images, 1, 28, 28, generator=g).to(DEVICE)


# ------------------------------------------------------------------ onglet 1 : génération
def generate(class_name, sampler, steps, w, n_images, seed):
    steps, n_images, seed = int(steps), int(n_images), int(seed)
    y = torch.full((n_images,), NAMES.index(class_name), device=DEVICE)
    x_T = _initial_noise(n_images, seed)
    torch.manual_seed(seed + 1)
    _sync()
    t0 = time.perf_counter()
    x = SAMPLERS[sampler](MODEL, DIFF, y, steps, x_T, w=float(w))
    _sync()
    dt = time.perf_counter() - t0

    grid = to_grid(x, nrow=max(1, n_images // 4) if n_images % 4 == 0 else 1)
    nfe = steps * nfe_per_step(float(w))
    info = (f"**Temps de génération : {dt:.2f} s** pour {n_images} image(s) "
            f"({1000 * dt / n_images:.0f} ms/image) — {sampler}, {steps} pas, w = {float(w):g}, "
            f"{nfe} évaluations du réseau par image — matériel : {DEVICE.upper()}")
    return _upscale(grid), info


# ------------------------------------------------------------------ onglet 2 : pas à pas
def _pair(x_t, x0, n_images):
    """Deux grilles côte à côte : image en cours x_t | prédiction x̂0 (colonne d'images)."""
    left = to_grid(x_t, nrow=n_images)
    right = to_grid(x0, nrow=n_images) if x0 is not None else np.ones_like(left)
    sep = np.ones((left.shape[0], 6))
    return _upscale(np.hstack([left, sep, right]), k=5)


def denoise_steps(class_name, sampler, steps, w, n_images, seed, speed):
    steps, n_images, seed = int(steps), int(n_images), int(seed)
    y = torch.full((n_images,), NAMES.index(class_name), device=DEVICE)
    x_T = _initial_noise(n_images, seed)

    states = [(0, None, x_T.clone(), None)]       # (pas, t, x_t, x̂0)

    def record(i, t, x, x0):
        states.append((i + 1, t, x.clamp(-1, 1).clone(), x0.clone()))

    torch.manual_seed(seed + 1)
    _sync()
    t0 = time.perf_counter()
    SAMPLERS[sampler](MODEL, DIFF, y, steps, x_T, w=float(w), callback=record)
    _sync()
    dt = time.perf_counter() - t0

    # Animation (le calcul est déjà terminé : on rejoue les étapes enregistrées)
    idx = np.unique(np.linspace(0, len(states) - 1, min(len(states), MAX_FRAMES + 1)).round().astype(int))
    delay = {"Lente": 0.35, "Normale": 0.15, "Rapide": 0.05}[speed]
    head = (f"{sampler}, {steps} pas, w = {float(w):g}, classe « {class_name} » — "
            f"calcul : {dt:.2f} s sur {DEVICE.upper()}")
    for k in idx:
        step, t, x_t, x0 = states[k]
        where = ("bruit pur initial, avant le premier pas" if step == 0
                 else f"pas {step} / {steps} (t = {t})")
        yield _pair(x_t, x0, n_images), f"**{where}** — {head}", None
        time.sleep(delay)

    # Frise : quelques étapes clés, une ligne par image
    snap = np.unique(np.linspace(0, len(states) - 1, min(len(states), N_SNAPSHOTS)).round().astype(int))
    film = torch.stack([states[k][2][r] for r in range(n_images) for k in snap])
    labels = ", ".join("bruit" if states[k][0] == 0 else f"pas {states[k][0]}" for k in snap)
    yield (_pair(states[-1][2], states[-1][3], n_images),
           f"**Terminé** — {head}\n\nFrise (de gauche à droite) : {labels}",
           _upscale(to_grid(film, nrow=n_images), k=4))


# ------------------------------------------------------------------ interface
with gr.Blocks(title="Diffusion Fashion-MNIST") as demo:
    gr.Markdown("# Diffusion conditionnelle sur Fashion-MNIST\n"
                "U-Net conditionnel, samplers DDPM / DDIM et Classifier-Free Guidance.")
    with gr.Tabs():
        with gr.Tab("Génération"):
            with gr.Row():
                with gr.Column(scale=1):
                    cls = gr.Dropdown(NAMES, value=NAMES[0], label="Classe")
                    sampler = gr.Radio(list(SAMPLERS), value="DDIM", label="Sampler")
                    steps = gr.Dropdown(STEP_CHOICES, value=20, label="Nombre de pas")
                    w = gr.Slider(0, 10, value=3, step=0.5,
                                  label="Guidance w  (1 = sans guidance, 0 = inconditionnel)")
                    n = gr.Slider(1, 16, value=8, step=1, label="Nombre d'images")
                    seed = gr.Number(value=0, precision=0, label="Graine (même graine = même bruit initial)")
                    btn = gr.Button("Générer", variant="primary")
                with gr.Column(scale=2):
                    out_img = gr.Image(label="Images générées", type="numpy")
                    out_txt = gr.Markdown()
            btn.click(generate, [cls, sampler, steps, w, n, seed], [out_img, out_txt])

        with gr.Tab("Débruitage pas à pas"):
            gr.Markdown("Le modèle part d'un **bruit pur** et le retire petit à petit. "
                        "À gauche : l'image en cours xₜ. À droite : ce que le réseau "
                        "prévoit comme image finale x̂₀ à ce pas.")
            with gr.Row():
                with gr.Column(scale=1):
                    cls2 = gr.Dropdown(NAMES, value="Robe", label="Classe")
                    sampler2 = gr.Radio(list(SAMPLERS), value="DDIM", label="Sampler")
                    steps2 = gr.Dropdown(TRACE_STEP_CHOICES, value=50, label="Nombre de pas")
                    w2 = gr.Slider(0, 10, value=2, step=0.5,
                                   label="Guidance w  (1 = sans guidance, 0 = inconditionnel)")
                    n2 = gr.Slider(1, 4, value=3, step=1, label="Nombre d'images")
                    seed2 = gr.Number(value=0, precision=0, label="Graine")
                    speed = gr.Radio(["Lente", "Normale", "Rapide"], value="Normale",
                                     label="Vitesse de l'animation")
                    btn2 = gr.Button("Lancer le débruitage", variant="primary")
                with gr.Column(scale=2):
                    anim = gr.Image(label="xₜ (gauche)  |  prédiction x̂₀ (droite)", type="numpy")
                    anim_txt = gr.Markdown()
                    film = gr.Image(label="Frise : du bruit à l'image", type="numpy")
            btn2.click(denoise_steps, [cls2, sampler2, steps2, w2, n2, seed2, speed],
                       [anim, anim_txt, film])

    demo.load(generate, [cls, sampler, steps, w, n, seed], [out_img, out_txt])  # exemple à l'ouverture


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    demo.launch(share=a.share, server_port=a.port)
