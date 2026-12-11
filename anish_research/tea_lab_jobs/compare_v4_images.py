import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path.home() / "tea-lab-jobs"))
from train_v4_neural import load_model, DATA, SPLIT, OUT
from train_lander_spatial_ae_v2 import Lunar

torch.set_num_threads(4)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = load_model()
checkpoint = torch.load(
    OUT / "v4_best.pt",
    map_location=device,
    weights_only=False
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

with np.load(DATA) as data, np.load(SPLIT) as split:
    dataset = Lunar(data, split["val"])
    indices = np.linspace(
        0, len(dataset) - 1, 8, dtype=int
    )
    samples = [dataset[int(i)] for i in indices]

images = torch.stack([x[0] for x in samples]).to(device)
states = torch.stack([x[1] for x in samples]).to(device)

with torch.no_grad():
    _, appearance = model.encode(images)
    reconstructed, background, alpha, xy = model.decode(
        states, appearance, return_parts=True
    )

def as_image(x):
    return (
        x.detach().cpu().permute(1, 2, 0)
        .clamp(0, 1).numpy()
    )

fig, axes = plt.subplots(8, 4, figsize=(14, 24))
titles = ["Original", "V4 neural", "V4 background", "V4 alpha"]

for row in range(8):
    panels = [
        as_image(images[row]),
        as_image(reconstructed[row]),
        as_image(background[row]),
        alpha[row, 0].detach().cpu().numpy()
    ]
    for col, panel in enumerate(panels):
        axes[row, col].imshow(
            panel, interpolation="nearest",
            cmap="gray" if col == 3 else None,
            vmin=0 if col == 3 else None,
            vmax=1 if col == 3 else None
        )
        axes[row, col].axis("off")
        if row == 0:
            axes[row, col].set_title(titles[col])

fig.tight_layout()
path = OUT / "v4_neural_comparison.png"
fig.savefig(path, dpi=250)
plt.close(fig)

mse = ((reconstructed - images) ** 2).mean().item()

print("V4 image MSE on 8 selected validation frames:", mse)
print("Saved:", path)
