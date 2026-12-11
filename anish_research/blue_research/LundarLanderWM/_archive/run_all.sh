#!/usr/bin/env bash
# Build the intervention cache, train, and score the rotation contract.
set -euo pipefail

DATA=${DATA:-pairs_192x128_v4}
RUN=${RUN:-runs/rotvae}
EPOCHS=${EPOCHS:-150}

mkdir -p logs

if [ ! -f "$DATA/pairs_train.npz" ]; then
  python -u build_pairs.py --size 192x128 --n-train 6000 --n-val 1500 --variants 4 \
    --out-dir "$DATA" 2>&1 | tee logs/build_pairs.log
fi

python -u train.py --data-dir "$DATA" --out-dir "$RUN" --epochs "$EPOCHS" \
  2>&1 | tee logs/train.log

python -u evaluate.py --ckpt "$RUN/model_best.pt" --data-dir "$DATA" --truth-sweep \
  2>&1 | tee logs/evaluate.log

# The ablation the contract is measured against: same data, same trunk, plain VAE.
python -u train.py --data-dir "$DATA" --out-dir "${RUN}_ablation" --epochs "$EPOCHS" \
  --w-cross 0 --w-equiv-rot 0 --w-equiv-inv 0 2>&1 | tee logs/train_ablation.log
python -u evaluate.py --ckpt "${RUN}_ablation/model_best.pt" --data-dir "$DATA" \
  2>&1 | tee logs/evaluate_ablation.log
