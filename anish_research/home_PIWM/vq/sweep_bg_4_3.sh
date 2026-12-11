#!/bin/bash
# Sweep lambda_bg = 4 and 3, filling in below the lambda_bg=5 point.
# Each run gets its own log and image directory so nothing is overwritten.
#
# Known points so far:
#   lambda_bg = 1     -> background drifts / corrupts
#   lambda_bg = 5     -> (running)
#   lambda_bg = 10    -> background fixed, x,y satisfied = 44.4%
#   lambda_bg = 1000  -> background fixed, x,y satisfied = 1.1% (correction crushed)
#
# Mahalanobis is intentionally NOT enabled here (no --lambda_mahal), so these
# runs isolate the background-preservation term.

set -u

VQ=outputs/vq/best_model.pth
EP=outputs/ep/best_physical_encoder.pth
DP=outputs/dp/best_physical_decoder.pth
DYN=outputs/dynamics/best.pt
TEST_DIR=../dynamic/data/lunar/lunar_discrete/train/shard_0029

for LBG in 4 3; do
    echo ""
    echo "==============================================="
    echo "  lambda_bg = $LBG"
    echo "==============================================="
    python solution1_extrinsic_discrete_guided_bg2.py \
        --vq_checkpoint "$VQ" \
        --ep_checkpoint "$EP" \
        --dp_checkpoint "$DP" \
        --dynamics_checkpoint "$DYN" \
        --test_dir "$TEST_DIR" \
        --residual_source true_next \
        --guidance direct \
        --max_files 20 \
        --lambda_bg "$LBG" \
        --save_images 5 \
        --image_dir "./guided_images_bg${LBG}" \
        2>&1 | tee "sweep_bg${LBG}.log"
done

echo ""
echo "==============================================="
echo "  Sweep complete."
echo "  Logs:   sweep_bg4.log, sweep_bg3.log"
echo "  Images: guided_images_bg4/, guided_images_bg3/"
echo "==============================================="
