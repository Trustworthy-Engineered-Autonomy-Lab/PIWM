from pathlib import Path
import ast
import json
import math
import sys

import numpy as np
from scipy.ndimage import label

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/anish.mannem/tea-lab/PIWM")
sys.path.insert(0, str(ROOT / "diffusion"))

from constraint_checker import extract_theta

DATA = Path("/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz")
SPLIT = Path("/blue/iruchkin/anish.mannem/spatial_comparison/baseline_final_recovery_01/split_indices.npz")
OUT = Path("/blue/iruchkin/anish.mannem/spatial_comparison/v2_8_validation")
OUT.mkdir(parents=True, exist_ok=True)

# Learned V2.4 geometry
W = np.array([
    [1.1102196, 0.0015192702],
    [0.00071605487, -1.1165155]
])
B = np.array([-0.00523388, 0.47027433])

def world_to_pixel(x, y):
    xy = np.tanh(W @ np.array([x, y]) + B)
    return np.array([
        (xy[0] + 1) * 64 - 0.5,
        (xy[1] + 1) * 48 - 0.5
    ])

def detect_center(image):
    rgb = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    r, g, b = [rgb[..., k].astype(np.int16) for k in range(3)]
    purple = (b > 100) & (b > g + 20) & (r > 50) & (r < 220)

    components, count = label(purple)
    if count == 0:
        return None

    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    component = int(np.argmax(sizes))

    if sizes[component] < 20:
        return None

    yy, xx = np.where(components == component)
    return np.array([xx.mean(), yy.mean()])

# Load the function definition without executing the diagnostic script.
def load_tip_width_estimator():
    path = Path.home() / "tea-lab-jobs/checker_v2_diagnostic.py"
    tree = ast.parse(path.read_text())
    fn = next(
        (n for n in tree.body
         if isinstance(n, ast.FunctionDef)
         and n.name == "estimate_candidates"),
        None
    )
    if fn is None:
        raise RuntimeError("estimate_candidates function not found")

    from constraint_checker import segment_lander

    namespace = {
        "np": np,
        "math": math,
        "segment_lander": segment_lander,
        "extract_theta": extract_theta,
    }
    module = ast.fix_missing_locations(
        ast.Module(body=[fn], type_ignores=[])
    )
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["estimate_candidates"]

estimate_candidates = load_tip_width_estimator()

def angle_error(pred, target):
    return abs(np.angle(np.exp(1j * (pred - target))))

with np.load(SPLIT) as split:
    ids = split["val"].copy()

position_errors = []
theta_errors = []
translation_errors = []
failures = {
    "position_detection": 0,
    "theta_detection": 0,
    "theta_estimator_error": 0,
}

# Process frames individually to limit memory usage.
with np.load(DATA) as data:
    for count, idx in enumerate(ids, 1):
        image = data["frame"][idx].astype(np.float32)
        if image.max() > 1:
            image /= 255.0

        x, y, theta = map(float, data["state"][idx, :3])

        detected = detect_center(image)
        expected = world_to_pixel(x, y)

        if detected is None:
            failures["position_detection"] += 1
        else:
            error = detected - expected
            position_errors.append(error.tolist())

            # Compare V2.4's predicted left/right displacements
            # against the requested world-space interventions.
            for dx in (-0.3, 0.3):
                target = world_to_pixel(x + dx, y)
                predicted_delta = target - expected

                # This tests the mapping itself, not image detection.
                translation_errors.append({
                    "dx": dx,
                    "delta_px": predicted_delta.tolist()
                })

        try:
            candidates = estimate_candidates(image)
            prediction = candidates.get("tip_width")
            if prediction is None or not np.isfinite(prediction):
                failures["theta_detection"] += 1
            else:
                theta_errors.append(
                    math.degrees(angle_error(float(prediction), theta))
                )
        except Exception:
            failures["theta_estimator_error"] += 1

        if count % 500 == 0:
            print(f"Processed {count}/{len(ids)}", flush=True)

position_errors = np.asarray(position_errors, dtype=float)
theta_errors = np.asarray(theta_errors, dtype=float)

def summary(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }

if len(position_errors):
    distances = np.linalg.norm(position_errors, axis=1)
    x_summary = summary(np.abs(position_errors[:, 0]))
    y_summary = summary(np.abs(position_errors[:, 1]))
    distance_summary = summary(distances)
    mean_offset = position_errors.mean(axis=0).tolist()
else:
    x_summary = y_summary = distance_summary = None
    mean_offset = None

report = {
    "experiment": "V2.8 physical geometry validation",
    "validation_frames": len(ids),
    "position_detected": len(position_errors),
    "position_detection_rate": len(position_errors) / len(ids),
    "theta_detected": len(theta_errors),
    "theta_detection_rate": len(theta_errors) / len(ids),
    "failures": failures,
    "absolute_x_error_pixels": x_summary,
    "absolute_y_error_pixels": y_summary,
    "euclidean_position_error_pixels": distance_summary,
    "mean_position_offset_pixels": mean_offset,
    "theta_error_degrees": summary(theta_errors),
    "theta_within_10_degrees": (
        float(np.mean(theta_errors <= 10))
        if len(theta_errors) else None
    ),
    "theta_within_15_degrees": (
        float(np.mean(theta_errors <= 15))
        if len(theta_errors) else None
    ),
    "translation_examples": translation_errors[:8],
    "limitations": [
        "Detected purple centroid is not necessarily the physical pivot.",
        "V2.4 XY mapping is learned, not simulator-certified.",
        "Translation examples measure model mapping displacement only.",
        "No transformed image is validated by this script.",
        "Theta estimator is a heuristic, not ground-truth segmentation."
    ]
}

path = OUT / "v28_validation_report.json"
path.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)

if len(position_errors):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(position_errors[:, 0], bins=50)
    axes[0].set_title("X position residual")
    axes[0].set_xlabel("Detected - V2.4 predicted (pixels)")
    axes[1].hist(position_errors[:, 1], bins=50)
    axes[1].set_title("Y position residual")
    axes[1].set_xlabel("Detected - V2.4 predicted (pixels)")
    fig.tight_layout()
    fig.savefig(OUT / "position_residuals.png", dpi=180)
    plt.close(fig)

if len(theta_errors):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(theta_errors, bins=60)
    ax.set_title("Tip-width theta estimation error")
    ax.set_xlabel("Absolute angular error (degrees)")
    ax.set_ylabel("Frames")
    fig.tight_layout()
    fig.savefig(OUT / "theta_errors.png", dpi=180)
    plt.close(fig)

print("Saved results to:", OUT, flush=True)
