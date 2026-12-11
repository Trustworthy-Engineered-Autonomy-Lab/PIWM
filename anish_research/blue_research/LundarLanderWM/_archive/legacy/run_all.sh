#!/usr/bin/env bash
# Full two-stage pipeline. Stage 1 never sees the physical state.
set -euo pipefail

# ---- data ------------------------------------------------------------------
# single frames, exactly as specified: 3000 train / 3000 val, disjoint episodes
python build_frames.py --n-train 3000 --n-val 3000 --stack 1 --out-dir data
# 4-frame stacks: same frames, plus the 3 predecessors, so stage 2 can see velocity
python build_frames.py --n-train 3000 --n-val 3000 --stack 4 --out-dir data_stack4

# ---- stage 1: unsupervised VAE ---------------------------------------------
python train_vae.py --data-dir data        --out-dir runs/vae        --epochs 300
python train_vae.py --data-dir data_stack4 --out-dir runs/vae_stack4 --epochs 300

# ---- stage 2: state read off the frozen latents ----------------------------
for arch in transformer mlp linear; do
  python train_probe.py --data-dir data --vae runs/vae/vae_best.pt \
      --arch "$arch" --out-dir "runs/probe_${arch}" --epochs 300
done

# with temporal context, the velocity dims become recoverable
for arch in transformer mlp linear; do
  python train_probe.py --data-dir data_stack4 --vae runs/vae_stack4/vae_best.pt \
      --arch "$arch" --out-dir "runs/probe_${arch}_stack4" --epochs 300
done

# ---- diagnostic: supervised ceiling ----------------------------------------
python oracle_probe.py --data-dir data        --epochs 100
python oracle_probe.py --data-dir data_stack4 --epochs 100
