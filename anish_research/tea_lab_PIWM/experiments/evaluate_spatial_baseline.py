import sys
import json
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spatial_ae"))
sys.path.insert(0, str(ROOT / "diffusion"))

from train_lander_spatial_ae import (
    SpatialLanderAE, StateFrames, parser,
    image_metrics, summarize
)
from constraint_checker import extract_theta, extract_xy

BASE = Path("/blue/iruchkin/anish.mannem/spatial_comparison")
CHECKPOINT = BASE / "frozen_baseline/spatial_ae_epoch20.pt"
SPLIT = BASE / "baseline_final_recovery_01/split_indices.npz"
OUT = BASE / "baseline_evaluation_epoch20"
DATA = Path(
    "/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/"
    "lunar_train_intrinsic.npz"
)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)

    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    assert ckpt["architecture"] == "SpatialLanderAE"
    channels = ckpt["model_state_dict"]["appearance_head.weight"].shape[0]

    model = SpatialLanderAE(channels).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    args = parser().parse_args([
        "--data", str(DATA),
        "--state-cols", "0", "1", "2",
    ])
    dataset = StateFrames(args)

    with np.load(SPLIT) as split:
        key = "val" if "val" in split.files else "validation"
        val = split[key].copy()

    assert len(np.unique(val)) == len(val)
    assert val.min() >= 0 and val.max() < len(dataset)

    loader = DataLoader(
        Subset(dataset, val),
        batch_size=32,
        shuffle=False,
        num_workers=2,
    )

    rows = []
    preview_real = []
    preview_recon = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            states = batch["state"].to(device)

            z = model.encode_latent(images)
            recon = model.decode(z)

            mse = (recon - images).square().mean((1, 2, 3))
            mae = (recon - images).abs().mean((1, 2, 3))
            physical = z[:, :3] - states
            physical[:, 2] = torch.atan2(
                torch.sin(physical[:, 2]),
                torch.cos(physical[:, 2])
            )

            real_np = images.permute(0, 2, 3, 1).cpu().numpy()
            recon_np = recon.permute(0, 2, 3, 1).cpu().numpy()
            err_np = physical.abs().cpu().numpy()

            for j, idx in enumerate(batch["index"].tolist()):
                metrics = image_metrics(
                    recon_np[j],
                    real_np[j],
                    float(dataset.theta[idx]),
                    extract_theta
                )

                xy = extract_xy(recon_np[j])
                true_state = dataset.states[idx]

                row = {
                    "index": int(idx),
                    "near": bool(dataset.meta[idx]["near"]),
                    "valid": bool(dataset.meta[idx]["valid"]),
                    "theta_labeled": True,
                    "total": float(mse[j]),
                    "global_bce": float("nan"),
                    "shape": float("nan"),
                    "mse": float(mse[j]),
                    "mae": float(mae[j]),
                    "latent_x_mae": float(err_np[j, 0]),
                    "latent_y_mae": float(err_np[j, 1]),
                    "latent_theta_mae": float(err_np[j, 2]),
                    "image_x_error": (
                        abs(float(xy[0]) - float(true_state[0]))
                        if xy is not None else float("nan")
                    ),
                    "image_y_error": (
                        abs(float(xy[1]) - float(true_state[1]))
                        if xy is not None else float("nan")
                    ),
                    **metrics,
                }
                rows.append(row)

                if len(preview_real) < 12:
                    preview_real.append(real_np[j])
                    preview_recon.append(recon_np[j])

    summary = summarize(rows)

    for group in summary:
        subset = [
            r for r in rows
            if group == "all"
            or (group == "near_ground" and r["near"])
            or (group == "not_near_ground" and not r["near"])
            or (group == "invalid_shape" and not r["valid"])
        ]
        for metric in (
            "mse", "mae",
            "latent_x_mae", "latent_y_mae",
            "latent_theta_mae",
            "image_x_error", "image_y_error"
        ):
            values = [
                r[metric] for r in subset
                if np.isfinite(r[metric])
            ]
            summary[group][metric] = (
                float(np.mean(values)) if values else None
            )

    with (OUT / "baseline_per_sample.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with (OUT / "baseline_metrics.json").open("w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(preview_real), 2,
        figsize=(8, 2.5 * len(preview_real))
    )

    for i, (real, pred) in enumerate(zip(preview_real, preview_recon)):
        axes[i, 0].imshow(np.clip(real, 0, 1))
        axes[i, 1].imshow(np.clip(pred, 0, 1))
        axes[i, 0].set_ylabel(f"Sample {i}")
        for ax in axes[i]:
            ax.axis("off")

    axes[0, 0].set_title("Original")
    axes[0, 1].set_title("Reconstruction")
    fig.tight_layout()
    fig.savefig(
        OUT / "reconstruction_comparison.png",
        dpi=120
    )
    plt.close(fig)

    print(json.dumps(summary, indent=2), flush=True)
    print("Evaluation complete:", OUT, flush=True)

if __name__ == "__main__":
    main()
