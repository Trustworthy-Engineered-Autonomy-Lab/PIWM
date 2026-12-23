import os
import time
import json
from pathlib import Path

import numpy as np

from constraint_checker import constraint_checker
from train_lander_spatial_ae_v2_1 import DATA, SPLIT

OUT = Path(
    "/blue/iruchkin/anish.mannem/"
    "spatial_comparison/checker_calibration_fast"
)
OUT.mkdir(parents=True, exist_ok=True)

RESULTS = OUT / "results.jsonl"
SUMMARY = OUT / "summary.json"

print("Loading validation dataset...", flush=True)
start = time.perf_counter()

with np.load(SPLIT) as split:
    ids = split["val"].copy()

with np.load(DATA) as data:
    # Materialize the arrays only once.
    frames = data["frame"][ids].copy()
    states = data["state"][ids, :3].copy()

print(
    f"Loaded {len(ids)} images in "
    f"{time.perf_counter()-start:.2f}s",
    flush=True
)

# Resume from previously saved results.
completed = {}

if RESULTS.exists():
    with RESULTS.open() as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                completed[row["index"]] = row

print(f"Already completed: {len(completed)}", flush=True)

start = time.perf_counter()
processed_now = 0

with RESULTS.open("a") as output:
    for i in range(len(ids)):
        if i in completed:
            continue

        image = frames[i]

        if image.shape[0] == 3 and image.shape[-1] != 3:
            image = np.transpose(image, (1, 2, 0))

        x, y, theta = map(float, states[i])

        result = constraint_checker(image, x, y, theta)

        row = {
            "index": int(i),
            "dataset_index": int(ids[i]),
            "visible": bool(result["visible"]),
            "theta_valid": bool(result["theta_valid"]),
            "x_err": (
                float(result["x_err"])
                if result["x_err"] is not None else None
            ),
            "y_err": (
                float(result["y_err"])
                if result["y_err"] is not None else None
            ),
            "theta_err": (
                float(result["theta_err"])
                if result["theta_err"] is not None else None
            )
        }

        output.write(json.dumps(row) + "\n")
        processed_now += 1

        if processed_now % 250 == 0:
            output.flush()
            os.fsync(output.fileno())

            elapsed = time.perf_counter() - start
            print(
                f"Processed {processed_now} new images; "
                f"elapsed={elapsed:.1f}s; "
                f"rate={processed_now/max(elapsed,1e-6):.2f}/s",
                flush=True
            )

    output.flush()

# Compute summary from persisted results.
rows = {}

with RESULTS.open() as f:
    for line in f:
        if line.strip():
            row = json.loads(line)
            rows[row["index"]] = row

ordered = [rows[i] for i in range(len(ids)) if i in rows]

n = len(ordered)
visible = [r for r in ordered if r["visible"]]
theta_valid = [
    r for r in visible if r["theta_err"] is not None
]

summary = {
    "total_expected": int(len(ids)),
    "total_completed": n,
    "visible": len(visible),
    "theta_valid": len(theta_valid),
    "threshold_results": {}
}

for tx, ty, degrees in [
    (0.05, 0.10, 10),
    (0.10, 0.15, 15)
]:
    tt = np.deg2rad(degrees)

    passed = sum(
        r["x_err"] is not None
        and r["y_err"] is not None
        and r["theta_err"] is not None
        and r["x_err"] <= tx
        and r["y_err"] <= ty
        and r["theta_err"] <= tt
        for r in ordered
    )

    summary["threshold_results"][
        f"x{tx}_y{ty}_theta{degrees}"
    ] = {
        "combined_pass": passed,
        "combined_fraction": passed / max(n, 1)
    }

for key in ["x_err", "y_err", "theta_err"]:
    values = np.array([
        r[key] for r in ordered
        if r[key] is not None and np.isfinite(r[key])
    ])

    if len(values):
        summary[key] = {
            "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90))
        }

SUMMARY.write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))

print("\n=== CALIBRATION SUMMARY ===")
print(json.dumps(summary, indent=2))
print("Saved:", SUMMARY)
