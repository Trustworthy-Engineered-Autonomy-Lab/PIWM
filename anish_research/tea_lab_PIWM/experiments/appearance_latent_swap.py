#!/usr/bin/env python3
"""Frozen Spatial AE appearance swap: hold target physical state, replace appearance with donor."""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spatial_ae"))
sys.path.insert(0, str(ROOT / "diffusion"))
from train_lander_spatial_ae import SpatialLanderAE
from constraint_checker import extract_theta, extract_xy

BASE = Path("/blue/iruchkin/anish.mannem/spatial_comparison")
DEFAULT_DATA = Path("/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz")
DEFAULT_CKPT = BASE / "frozen_baseline/spatial_ae_epoch20.pt"
DEFAULT_SPLIT = BASE / "baseline_final_recovery_01/split_indices.npz"
DEFAULT_OUT = BASE / "appearance_swap_epoch20"


def circular_abs(a, b):
    return float(abs(np.arctan2(np.sin(a - b), np.cos(a - b))))


def theta_of(img):
    t = extract_theta(img)
    return float(t) if t is not None and np.isfinite(t) else None


def xy_of(img):
    xy = extract_xy(img)
    return [float(xy[0]), float(xy[1])] if xy is not None else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be >= 2")
    args.out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ckpt.get("architecture") != "SpatialLanderAE":
        raise ValueError("Expected SpatialLanderAE checkpoint")
    channels = ckpt["model_state_dict"]["appearance_head.weight"].shape[0]
    model = SpatialLanderAE(channels).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    print(f"Device: {device}; checkpoint epoch: {ckpt['epoch']}", flush=True)

    with np.load(args.split) as f:
        split_key = "val" if "val" in f.files else "validation"
        val_indices = f[split_key].copy()
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(val_indices, size=min(args.samples, len(val_indices)), replace=False)
    # Roll creates a guaranteed different donor for every target.
    donors = np.roll(chosen, 1)
    with np.load(args.data) as f:
        target_images = f["frame"][chosen].astype(np.float32)
        donor_images = f["frame"][donors].astype(np.float32)
    if max(target_images.max(), donor_images.max()) > 1.0:
        target_images /= 255.0
        donor_images /= 255.0

    def as_tensor(images):
        return torch.from_numpy(images).permute(0, 3, 1, 2).to(device)

    with torch.no_grad():
        z_target = model.encode_latent(as_tensor(target_images))
        z_donor = model.encode_latent(as_tensor(donor_images))
        # First 3 dimensions = target predicted (x,y,theta); remainder = donor appearance.
        z_swap = torch.cat([z_target[:, :3], z_donor[:, 3:]], dim=1)
        baseline = model.decode(z_target).permute(0, 2, 3, 1).cpu().numpy()
        swapped = model.decode(z_swap).permute(0, 2, 3, 1).cpu().numpy()

    n = len(chosen)
    fig, axes = plt.subplots(n, 4, figsize=(12, 2.6 * n), squeeze=False)
    for j, title in enumerate(["Target original", "Target reconstruction", "Donor original", "Swapped appearance"]):
        axes[0, j].set_title(title)
    rows = []
    for i in range(n):
        imgs = [target_images[i], baseline[i], donor_images[i], swapped[i]]
        for j, img in enumerate(imgs):
            axes[i, j].imshow(np.clip(img, 0, 1))
            axes[i, j].axis("off")
        axes[i, 0].set_ylabel(f"Target {chosen[i]}\nDonor {donors[i]}", fontsize=8)

        # Foreground-centric region around the target's reconstructed lander.
        # Restrict to upper 75% to avoid ground dominating the difference.
        h, w, _ = baseline[i].shape
        top = int(0.75 * h)
        diff = np.abs(swapped[i] - baseline[i])
        base_theta = theta_of(baseline[i])
        swap_theta = theta_of(swapped[i])
        base_xy = xy_of(baseline[i])
        swap_xy = xy_of(swapped[i])
        rows.append({
            "target_index": int(chosen[i]),
            "donor_index": int(donors[i]),
            "full_image_mae": float(diff.mean()),
            "upper_image_mae": float(diff[:top].mean()),
            "baseline_theta_rad": base_theta if base_theta is not None else "",
            "swapped_theta_rad": swap_theta if swap_theta is not None else "",
            "theta_change_rad": circular_abs(base_theta, swap_theta) if base_theta is not None and swap_theta is not None else "",
            "baseline_x": base_xy[0] if base_xy else "",
            "baseline_y": base_xy[1] if base_xy else "",
            "swapped_x": swap_xy[0] if swap_xy else "",
            "swapped_y": swap_xy[1] if swap_xy else "",
            "image_x_change": abs(base_xy[0] - swap_xy[0]) if base_xy and swap_xy else "",
            "image_y_change": abs(base_xy[1] - swap_xy[1]) if base_xy and swap_xy else "",
        })
    fig.tight_layout()
    fig.savefig(args.out / "appearance_swap_grid.png", dpi=150)
    plt.close(fig)

    with (args.out / "appearance_swap_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def mean_valid(key):
        vals = [r[key] for r in rows if r[key] != ""]
        return float(np.mean(vals)) if vals else None

    summary = {
        "pairs": n,
        "checkpoint_epoch": int(ckpt["epoch"]),
        "note": "All comparisons hold the target encoded x,y,theta fixed; only appearance latent is replaced.",
        "mean_full_image_mae": mean_valid("full_image_mae"),
        "mean_upper_image_mae": mean_valid("upper_image_mae"),
        "paired_theta_detected": sum(r["theta_change_rad"] != "" for r in rows),
        "mean_extracted_theta_change_rad": mean_valid("theta_change_rad"),
        "mean_extracted_x_change": mean_valid("image_x_change"),
        "mean_extracted_y_change": mean_valid("image_y_change"),
    }
    (args.out / "appearance_swap_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print("Grid:", args.out / "appearance_swap_grid.png", flush=True)
    print("APPEARANCE SWAP COMPLETED", flush=True)


if __name__ == "__main__":
    main()
