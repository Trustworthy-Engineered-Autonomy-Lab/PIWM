#!/usr/bin/env python3
"""Frozen SpatialLanderAE theta intervention: change state theta, hold appearance/x/y fixed."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spatial_ae"))
sys.path.insert(0, str(ROOT / "diffusion"))
from train_lander_spatial_ae import SpatialLanderAE
from constraint_checker import extract_theta

BASE = Path("/blue/iruchkin/anish.mannem/spatial_comparison")
DATA = Path("/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz")
CHECKPOINT = BASE / "frozen_baseline/spatial_ae_epoch20.pt"
SPLIT = BASE / "baseline_final_recovery_01/split_indices.npz"
OUTPUT = BASE / "theta_intervention_epoch20"
OFFSETS = [-90, -45, 0, 45, 90]


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=OUTPUT)
    args = ap.parse_args()
    if args.samples < 1:
        ap.error("--samples must be positive")
    args.out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    channels = ckpt["model_state_dict"]["appearance_head.weight"].shape[0]
    model = SpatialLanderAE(channels).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    print(f"Device={device}, checkpoint_epoch={ckpt['epoch']}, appearance_channels={channels}", flush=True)

    with np.load(SPLIT) as split:
        key = "val" if "val" in split.files else "validation"
        indices = split[key].copy()
    with np.load(DATA) as data:
        frames = data["frame"]
        states = data["state"][:, :3].astype(np.float32)
        rng = np.random.default_rng(args.seed)
        selected = rng.choice(indices, size=min(args.samples, len(indices)), replace=False)
        originals = frames[selected].copy()
        true_states = states[selected].copy()

    if originals.dtype == np.uint8 or originals.max() > 1:
        originals = originals.astype(np.float32) / 255.0
    else:
        originals = originals.astype(np.float32)
    x = torch.from_numpy(originals).permute(0, 3, 1, 2).to(device)

    rows = []
    ncols = len(OFFSETS) + 1
    fig, axes = plt.subplots(len(selected), ncols, figsize=(3 * ncols, 2.7 * len(selected)), squeeze=False)

    with torch.no_grad():
        encoded = model.encode_latent(x)
        # Keep the appearance channels and predicted x,y constant for each image.
        base_theta = encoded[:, 2].clone()
        for col, offset in enumerate([None] + OFFSETS):
            if offset is None:
                generated = originals
                title = "Original"
            else:
                z = encoded.clone()
                z[:, 2] = torch.atan2(
                    torch.sin(base_theta + np.deg2rad(offset)),
                    torch.cos(base_theta + np.deg2rad(offset)),
                )
                generated = model.decode(z).permute(0, 2, 3, 1).cpu().numpy()
                title = f"{offset:+d}°" if offset else "Baseline 0°"
            axes[0, col].set_title(title)
            for row_i, idx in enumerate(selected):
                img = generated[row_i]
                axes[row_i, col].imshow(np.clip(img, 0, 1))
                axes[row_i, col].axis("off")
                if col == 0:
                    axes[row_i, col].set_ylabel(f"Index {idx}", fontsize=9)
                extracted = extract_theta(img)
                if offset is not None:
                    expected = float(wrap(float(base_theta[row_i].cpu()) + np.deg2rad(offset)))
                    rows.append({
                        "index": int(idx),
                        "offset_deg": int(offset),
                        "encoded_theta_rad": float(base_theta[row_i].cpu()),
                        "true_theta_rad": float(true_states[row_i, 2]),
                        "target_theta_rad": expected,
                        "extracted_theta_rad": float(extracted) if extracted is not None and np.isfinite(extracted) else "",
                        "theta_error_rad": float(abs(wrap(extracted - expected))) if extracted is not None and np.isfinite(extracted) else "",
                    })
    fig.tight_layout()
    fig.savefig(args.out / "theta_intervention_grid.png", dpi=150)
    plt.close(fig)

    with (args.out / "theta_intervention_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for offset in OFFSETS:
        group = [r for r in rows if r["offset_deg"] == offset]
        errs = [r["theta_error_rad"] for r in group if r["theta_error_rad"] != ""]
        summary[str(offset)] = {
            "count": len(group),
            "theta_detected": len(errs),
            "theta_pass_0_30_rad": sum(e <= 0.30 for e in errs),
            "theta_pass_rate_all": sum(e <= 0.30 for e in errs) / len(group),
            "mean_error_rad_detected": float(np.mean(errs)) if errs else None,
        }
    (args.out / "theta_intervention_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Grid: {args.out / 'theta_intervention_grid.png'}", flush=True)
    print(f"CSV: {args.out / 'theta_intervention_metrics.csv'}", flush=True)
    print("THETA INTERVENTION COMPLETED", flush=True)


if __name__ == "__main__":
    main()
