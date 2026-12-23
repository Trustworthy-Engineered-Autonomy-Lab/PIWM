#!/usr/bin/env python3
"""Read-only Lunar Lander geometry diagnostics for V2/V2.1/V2.3.

GT-pose rendering and predicted-pose rendering are reported separately.
Purple-pixel masks are proxies, not ground-truth object segmentations.
Rotation tests measure internal consistency, NOT true angle accuracy.
"""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from evaluate_spatial_ae_v2_1 import load_models, batch_images
from train_lander_spatial_ae_v2_1 import DATA, SPLIT, CKPT, V2_CKPT, OUT as V21_OUT, purple_mask
from train_lander_spatial_ae_v2_3 import OUT as V23_OUT


def mean_dict(values):
    return {key: {"mean": float(np.mean(v)) if v else None, "count": len(v)}
            for key, v in values.items()}


def add(stats, name, tensor, valid=None):
    arr = tensor.detach().float().cpu().numpy().reshape(-1)
    if valid is not None:
        arr = arr[valid.detach().cpu().numpy().astype(bool).reshape(-1)]
    stats.setdefault(name, []).extend(arr.tolist())


def centroid(mask):
    b, _, h, w = mask.shape
    ys = torch.linspace(-1+1/h, 1-1/h, h, device=mask.device)
    xs = torch.linspace(-1+1/w, 1-1/w, w, device=mask.device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    mass = mask.sum((1, 2, 3))
    cx = (mask[:, 0] * xx).sum((1, 2)) / mass.clamp_min(1e-8)
    cy = (mask[:, 0] * yy).sum((1, 2)) / mass.clamp_min(1e-8)
    return torch.stack((cx, cy), 1), mass


def dice_iou(a, b):
    aa, bb = a > .5, b > .5
    inter = (aa & bb).sum((1, 2, 3)).float()
    union = (aa | bb).sum((1, 2, 3)).float()
    return inter / union.clamp_min(1)


def rotation_warp(mask, angle):
    # Rotation about image center in normalized coordinates; spatial aspect
    # ratio corrected so rotations are geometrically correct in pixel space.
    n, _, h, w = mask.shape
    c, s = math.cos(angle), math.sin(angle)
    a = torch.zeros(n, 2, 3, device=mask.device, dtype=mask.dtype)
    a[:, 0, 0] = c
    a[:, 0, 1] = -s * h / w
    a[:, 1, 0] = s * w / h
    a[:, 1, 1] = c
    grid = F.affine_grid(a, mask.shape, align_corners=False)
    return F.grid_sample(mask, grid, align_corners=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--split", type=Path, default=SPLIT)
    ap.add_argument("--v1", type=Path, default=CKPT)
    ap.add_argument("--v2", type=Path, default=V2_CKPT)
    ap.add_argument("--v21", type=Path, default=V21_OUT/"v2_1_best.pt")
    ap.add_argument("--v23", type=Path, default=V23_OUT/"v2_3_best.pt")
    ap.add_argument("--out", type=Path, default=V23_OUT/"geometry_diagnostic")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-samples", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded, _ = load_models(device, args.v1, args.v2, args.v21)
    v23 = copy.deepcopy(loaded["V2.1"])
    ckpt = torch.load(args.v23, map_location="cpu", weights_only=False)
    if ckpt.get("architecture") != "PoseAEV23":
        raise ValueError("Not a V2.3 checkpoint")
    v23.load_state_dict(ckpt["model_state_dict"], strict=True)
    models = {"V2": loaded["V2"], "V2.1": loaded["V2.1"], "V2.3": v23}
    for m in models.values():
        m.eval()
    stats = {k: {} for k in models}
    with np.load(args.data) as data, np.load(args.split) as split, torch.inference_mode():
        ids = split["val"]
        if args.max_samples:
            ids = ids[:args.max_samples]
        for offset in range(0, len(ids), args.batch_size):
            images, states = batch_images(data, ids[offset:offset+args.batch_size], device)
            gt_mask = purple_mask(images)
            gt_center, gt_mass = centroid(gt_mask)
            valid = gt_mass >= 3
            for name, model in models.items():
                predicted_pose, appearance = model.encode(images)
                add(stats[name], "pose_x_mae", (predicted_pose[:, 0]-states[:, 0]).abs())
                add(stats[name], "pose_y_mae", (predicted_pose[:, 1]-states[:, 1]).abs())
                theta_delta = torch.atan2(torch.sin(predicted_pose[:, 2]-states[:, 2]),
                                          torch.cos(predicted_pose[:, 2]-states[:, 2]))
                add(stats[name], "pose_theta_mae_radians", theta_delta.abs())
                add(stats[name], "pose_theta_mae_degrees", theta_delta.abs()*180/math.pi)
                recon, bg, alpha, xy = model.decode(states, appearance, return_parts=True)
                pred_recon = model.decode(predicted_pose, appearance)
                add(stats[name], "gt_pose_full_mse", ((recon-images)**2).mean((1,2,3)))
                add(stats[name], "predicted_pose_full_mse", ((pred_recon-images)**2).mean((1,2,3)))
                add(stats[name], "alpha_proxy_iou", dice_iou(alpha, gt_mask), valid)
                alpha_center, alpha_mass = centroid(alpha)
                center_error = torch.linalg.vector_norm(alpha_center-gt_center, dim=1)
                add(stats[name], "alpha_vs_purple_center_error_normalized", center_error, valid)
                add(stats[name], "xy_vs_purple_center_error_normalized",
                    torch.linalg.vector_norm(xy-gt_center, dim=1), valid)
                add(stats[name], "alpha_area_fraction", alpha.mean((1,2,3)))
                add(stats[name], "purple_area_fraction", gt_mask.mean((1,2,3)))
                # Geometry: rotation by +90 then -90 of alpha should recover it
                # only for objects sufficiently far from frame boundaries.
                plus_pose = states.clone()
                plus_pose[:, 2] += math.pi/2
                _, plus_bg, plus_alpha, _ = model.decode(plus_pose, appearance, return_parts=True)
                add(stats[name], "theta90_alpha_area_relative_change",
                    (plus_alpha.sum((1,2,3))-alpha.sum((1,2,3))).abs()
                    / alpha.sum((1,2,3)).clamp_min(1e-8))
                add(stats[name], "theta90_background_mae",
                    (plus_bg-bg).abs().mean((1,2,3)))
                # A purely diagnostic image-center cycle, affected by clipping
                # and interpolation. Not a direct model pose-angle accuracy test.
                rotated = rotation_warp(alpha, math.pi/2)
                cycled = rotation_warp(rotated, -math.pi/2)
                add(stats[name], "image_center_warp_cycle_alpha_mae",
                    (cycled-alpha).abs().mean((1,2,3)))
            print(f"Processed {min(offset+args.batch_size,len(ids))}/{len(ids)}", flush=True)
    report = {
        "samples": len(ids),
        "important_limitations": [
            "All image-to-state pose errors are in dataset state units, except theta degrees/radians.",
            "Purple mask is a color proxy and omits lander parts; centroid and IoU are approximate.",
            "The image-center warp cycle measures interpolation/clipping, not learned rotation accuracy.",
            "Rotation area change is affected by image boundary clipping.",
            "No ground-truth rotated images or segmentation labels: physical rotation correctness cannot be certified."
        ],
        "models": {name: mean_dict(m) for name, m in stats.items()}
    }
    path = args.out/"geometry_metrics.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved: {path}", flush=True)


if __name__ == "__main__":
    main()
