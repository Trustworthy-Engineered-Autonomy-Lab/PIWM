import sys
import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/home/anish.mannem/tea-lab/PIWM")
sys.path.insert(0, str(ROOT / "spatial_ae"))

from evaluate_spatial_ae_v2_1 import load_models, batch_images
from evaluate_spatial_ae_v2_4 import load_checkpoint
from train_lander_spatial_ae_v2_1 import DATA, SPLIT, CKPT, V2_CKPT, OUT as V21_OUT
from train_lander_spatial_ae_v2_3 import OUT as V23_OUT
from train_lander_spatial_ae_v2_4 import OUT as V24_OUT

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(
    "/blue/iruchkin/anish.mannem/spatial_comparison/"
    "ivan_background_composite"
)
OUT.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, flush=True)

base, _ = load_models(
    device,
    CKPT,
    V2_CKPT,
    V21_OUT / "v2_1_best.pt"
)

models = {}

for name, path, expected in [
    ("V2.3", V23_OUT / "v2_3_best.pt", "PoseAEV23"),
    ("V2.4", V24_OUT / "v2_4_best.pt", "PoseAEV24"),
]:
    model = copy.deepcopy(base["V2.1"])
    load_checkpoint(model, path, expected)
    models[name] = model.to(device).eval()

with np.load(DATA) as data, np.load(SPLIT) as split:
    ids = split["val"][:8]
    images, states = batch_images(data, ids, device)

def remove_original_lander(image, bg, alpha):
    # Expand the removal region to reduce original-lander ghosting.
    removal = F.max_pool2d(alpha, kernel_size=13, stride=1, padding=6)
    removal = (removal * 2.0).clamp(0, 1)
    return image * (1 - removal) + bg * removal

def composite(image, model, state, mode):
    _, appearance = model.encode(image)

    original, bg, alpha, _ = model.decode(
        state, appearance, return_parts=True
    )

    clean_background = remove_original_lander(image, bg, alpha)

    target = state.clone()

    if mode == "right":
        target[:, 0] += 0.3
    elif mode == "left":
        target[:, 0] -= 0.3
    elif mode == "rotate":
        target[:, 2] += math.pi / 2

    generated, _, new_alpha, _ = model.decode(
        target, appearance, return_parts=True
    )

    # Recover the model's foreground color from its rendered output.
    # This is approximate where alpha is very small.
    foreground = (
        generated - bg * (1 - new_alpha)
    ) / new_alpha.clamp_min(1e-5)

    foreground = foreground.clamp(0, 1)

    result = (
        clean_background * (1 - new_alpha)
        + foreground * new_alpha
    )

    return original, result

def to_numpy(t):
    return (
        t.detach()
        .cpu()
        .permute(1, 2, 0)
        .clamp(0, 1)
        .numpy()
    )

with torch.inference_mode():
    for name, model in models.items():
        panels = [("Original", images)]

        for mode, label in [
            ("same", "Recomposited"),
            ("left", "Move left"),
            ("right", "Move right"),
            ("rotate", "Rotate +90°"),
        ]:
            outputs = []

            for i in range(len(images)):
                _, result = composite(
                    images[i:i+1],
                    model,
                    states[i:i+1],
                    mode
                )
                outputs.append(result)

            panels.append((label, torch.cat(outputs, dim=0)))

        fig, axes = plt.subplots(
            len(images), len(panels),
            figsize=(3.5 * len(panels), 2.8 * len(images)),
            squeeze=False
        )

        for i in range(len(images)):
            for j, (label, panel) in enumerate(panels):
                axes[i, j].imshow(
                    to_numpy(panel[i]),
                    interpolation="nearest"
                )
                axes[i, j].axis("off")
                if i == 0:
                    axes[i, j].set_title(label, fontsize=12)

        fig.tight_layout()
        path = OUT / f"{name.replace('.', '_')}_composite.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)

        print("Saved:", path, flush=True)

print("Finished.", flush=True)
