#!/usr/bin/env bash
# The whole pipeline, in the order the pieces become testable.
#
# Each stage is skipped if its output is already on disk, so this is safe to
# re-run and safe to interrupt.  The two expensive stages are the encoder (~4 h
# on one laptop GPU) and the trajectory cache (~45 min on 14 cores); everything
# else is minutes.
#
#   ./run_all.sh                  the lot
#   STAGES="wm bench" ./run_all.sh   just the cheap end
set -euo pipefail

PAIRS=${PAIRS:-pairs_192x128_c96_v4}
TRAJ=${TRAJ:-traj_192x128_v2}
ENC=${ENC:-runs/rotvae_v2}
TIERS=${TIERS:-"equiv mlp physics"}
ENC_EPOCHS=${ENC_EPOCHS:-80}
WM_EPOCHS=${WM_EPOCHS:-40}
STAGES=${STAGES:-"pairs probe encoder traj wm bench"}
WORKERS=${WORKERS:-14}

mkdir -p logs figures
has() { [[ " $STAGES " == *" $1 "* ]]; }

# 1-2. the intervention cache, now with a 96x96 window cut from the native render
if has pairs && [ ! -f "$PAIRS/pairs_meta.json" ]; then
  python -u build_pairs.py --out-dir "$PAIRS" --n-train 6000 --n-val 1500 --variants 4 \
    2>&1 | tee logs/build_pairs.log
fi

# The probe that *explains* whatever the encoder run produces: same lander, same
# place, 110 pixels of it against 1005.  Minutes, and not a gate on anything.
if has probe; then
  python -u probe_readout.py --data-dir "$PAIRS" --out figures/readout_probe.png \
    2>&1 | tee logs/probe_readout.log
fi

# 3. encoder v2: two inputs, no localiser, no equivariance warmup
if has encoder && [ ! -f "$ENC/model_best.pt" ]; then
  python -u train.py --data-dir "$PAIRS" --out-dir "$ENC" --epochs "$ENC_EPOCHS" \
    2>&1 | tee logs/train_encoder.log
fi
if has encoder && [ ! -f "$ENC/eval/report.json" ]; then
  python -u evaluate.py --ckpt "$ENC/model_best.pt" --data-dir "$PAIRS" \
    2>&1 | tee logs/eval_encoder.log
fi

# 5. the trajectory cache under the new encoder, then the position probe on it
if has traj && [ ! -f "$TRAJ/traj_meta.json" ]; then
  python -u build_traj.py --out-dir "$TRAJ" --ckpt "$ENC/model_best.pt" \
    --n-val 3000 --n-val-masks 1500 --workers "$WORKERS" 2>&1 | tee logs/build_traj.log
fi
if has traj; then
  python -u probe_position.py --data-dir "$TRAJ" --out runs/probe_pos_v2.pt \
    2>&1 | tee logs/probe_pos_v2.log
fi

# 4+5. the ladder
if has wm; then
  for tier in $TIERS; do
    python -u train_wm.py --data-dir "$TRAJ" --transition "$tier" --epochs "$WM_EPOCHS" \
      2>&1 | tee "logs/train_wm_${tier}.log"
    python -u eval_wm.py --ckpt "runs/wm_${tier}/model_best.pt" --data-dir "$TRAJ" \
      --enc-ckpt "$ENC/model_best.pt" --pixels --pos-probe runs/probe_pos_v2.pt \
      2>&1 | tee "logs/eval_wm_${tier}.log"
  done
fi

# the figures, and the one flight stepped by hand
if has bench; then
  python -u benchmark.py --out figures 2>&1 | tee logs/benchmark.log
  # the same rollouts re-scored in degrees and pixels -- see doc/report_wm.pdf
  python -u benchmark_wm.py --out figures/wm_benchmark 2>&1 | tee logs/benchmark_wm.log
  # the two write-ups, if a LaTeX toolchain is on this machine
  command -v latexmk >/dev/null && make -C doc 2>&1 | tee logs/doc.log || true
  python -u demo_trajectory.py --ckpt "$ENC/model_best.pt" --traj-dir "$TRAJ" \
    --wm runs/wm_equiv/model_best.pt --figure --gif 2>&1 | tee logs/demo_wm.log
fi
