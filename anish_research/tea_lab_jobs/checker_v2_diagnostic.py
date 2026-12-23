import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import skew as scipy_skew

ROOT = Path("/home/anish.mannem/tea-lab/PIWM")
sys.path.insert(0, str(ROOT / "diffusion"))

from constraint_checker import segment_lander, extract_theta

DATA = Path("/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz")
SPLIT = Path("/blue/iruchkin/anish.mannem/spatial_comparison/baseline_final_recovery_01/split_indices.npz")
OUT = Path("/blue/iruchkin/anish.mannem/spatial_comparison/checker_calibration_fast")
OUT.mkdir(parents=True, exist_ok=True)

def angle_error(pred, true):
    return abs(np.angle(np.exp(1j * (pred - true))))

def estimate_candidates(image):
    result = segment_lander(image)
    if result is None:
        return None

    xs, ys, _ = result
    cx, cy = xs.mean(), ys.mean()

    pts = np.stack([xs - cx, -(ys - cy)], axis=1).astype(float)
    cov = np.cov(pts.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, np.argmin(eigvals)]

    projections = pts @ axis

    # Candidate 1: original theta estimator
    original = extract_theta(image)

    # Candidate 2: select the axis direction pointing upward
    up_axis = axis if axis[1] >= 0 else -axis

    # Candidate 3: choose direction with fewer pixels at its tip
    # This assumes the lander's head is narrower than its base.
    q = np.percentile(np.abs(projections), 65)
    positive = projections >= q
    negative = projections <= -q

    if positive.sum() and negative.sum():
        pos_spread = np.std(pts[positive] @ np.array([-axis[1], axis[0]]))
        neg_spread = np.std(pts[negative] @ np.array([-axis[1], axis[0]]))
        tip_axis = axis if pos_spread < neg_spread else -axis
    else:
        tip_axis = up_axis

    def to_theta(v):
        return np.arctan2(
            np.sin(np.arctan2(v[1], v[0]) - np.pi/2),
            np.cos(np.arctan2(v[1], v[0]) - np.pi/2)
        )

    return {
        "original": original,
        "upward": to_theta(up_axis),
        "tip_width": to_theta(tip_axis),
    }

def summarize(errors):
    e = np.array(errors, dtype=float)
    return {
        "count": int(len(e)),
        "median_deg": float(np.rad2deg(np.median(e))),
        "mean_deg": float(np.rad2deg(np.mean(e))),
        "p90_deg": float(np.rad2deg(np.percentile(e, 90))),
        "within_10_deg": float(np.mean(e <= np.deg2rad(10))),
        "within_15_deg": float(np.mean(e <= np.deg2rad(15))),
        "above_90_deg": int(np.sum(e > np.pi/2)),
    }

with np.load(SPLIT) as split:
    print("Split keys:", split.files, flush=True)
    ids = split["val"].copy()

with np.load(DATA) as data:
    frames = data["frame"][ids].copy()
    states = data["state"][ids, :3].copy()

errors = {"original": [], "upward": [], "tip_width": []}

for i, (frame, state) in enumerate(zip(frames, states)):
    candidates = estimate_candidates(frame)
    if candidates is None:
        continue

    true_theta = float(state[2])

    for name, pred in candidates.items():
        if pred is not None:
            errors[name].append(angle_error(pred, true_theta))

    if (i + 1) % 500 == 0:
        print(f"Processed {i+1}/{len(frames)}", flush=True)

summary = {name: summarize(vals) for name, vals in errors.items()}

path = OUT / "checker_v2_theta_comparison.json"
path.write_text(json.dumps(summary, indent=2))

print(json.dumps(summary, indent=2))
print("Saved:", path)
