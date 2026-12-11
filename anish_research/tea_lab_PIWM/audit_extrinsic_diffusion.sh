#!/usr/bin/env bash
set -u

cd "$HOME/tea-lab/PIWM" || exit 1

OUT=extrinsic_diffusion_audit.txt

{
  echo '=== REPO REVISION ==='
  git rev-parse --short HEAD

  echo '=== AVAILABLE RELEVANT CHECKPOINTS ==='

  for dir in \
    /blue/iruchkin/aj.byreddy/tea_lab/checkpoints \
    /blue/iruchkin/anish.mannem/spatial_comparison \
    "$PWD/checkpoints" \
    "$PWD/runs"; do

    if [ -d "$dir" ]; then
      find "$dir" -maxdepth 4 -type f \
        \( -name '*.pt' -o -name '*.pth' \
        -o -name '*mean.npy' -o -name '*std.npy' \) \
        -printf '%p (%s bytes)\n' 2>/dev/null | head -100
    else
      echo "MISSING DIRECTORY: $dir"
    fi
  done

  echo '=== DIFFUSION SOURCE IMPORTS ==='

  grep -nE '^(from |import )' \
    diffusion/{setup.py,ncsnpp_linear.py,train_score_net.py,solution1_intrinsic_gt_guided.py} || true

  echo '=== LOCAL EXTRINSIC TRAINING OUTPUTS ==='

  find experiments -maxdepth 2 -type f \
    \( -name '*.slurm' -o -name '*.pt' \) \
    -print | sort

  echo '=== DATASET KEYS AND SHAPES ==='

  python - <<'PY'
import numpy as np
from pathlib import Path

paths = [
    Path('/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz'),
    Path('/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_test_intrinsic.npz')
]

for p in paths:
    if not p.exists():
        print('MISSING:', p)
        continue

    with np.load(p, allow_pickle=False) as d:
        print(p)
        for k in d.files:
            print(' ', k, d[k].shape, d[k].dtype)
PY

} 2>&1 | tee "$OUT"

echo "Saved: $PWD/$OUT"
