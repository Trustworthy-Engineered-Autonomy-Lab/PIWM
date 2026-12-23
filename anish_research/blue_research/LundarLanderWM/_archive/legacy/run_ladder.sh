#!/usr/bin/env bash
# Resolution ladder: the same 3000/3000 frames re-rendered at four resolutions,
# run through an unmodified oracle_probe.py.  Same episodes, same timesteps,
# same architecture, same hyperparameters -- resolution is the only variable.
#
# The recorded 128x96 baseline (runs/oracle_data) scored angle R^2 0.090.
set -u
EPOCHS=${EPOCHS:-100}
BS=${BS:-64}
for size in 144x96 192x128 288x192 384x256; do
  d="data_r${size}"
  out="runs/oracle_r${size}"
  if [[ ! -f "$d/frames_train.npz" ]]; then echo "skip $size: no $d"; continue; fi
  if [[ -f "$out/final_metrics.json" ]]; then echo "skip $size: already done"; continue; fi
  echo "=== $size (batch $BS) ==="
  python -u oracle_probe.py --data-dir "$d" --out-dir "$out" \
      --epochs "$EPOCHS" --batch-size "$BS" || echo "FAILED $size"
done
