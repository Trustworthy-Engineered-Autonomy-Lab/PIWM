#!/bin/bash
python -u solution1_extrinsic_guided_v4.py \
  --vq_checkpoint outputs/vq/best_model.pth \
  --ep_checkpoint outputs/ep/best_physical_encoder.pth \
  --dp_checkpoint outputs/dp/best_physical_decoder.pth \
  --dynamics_checkpoint outputs/dynamics/best.pt \
  --score_checkpoint outputs/score_extrinsic_v4/best.pt \
  --residual_mean outputs/score_extrinsic_v4/r_mean.npy \
  --residual_std outputs/score_extrinsic_v4/r_std.npy \
  --test_dir ../dynamic/data/lunar/lunar_discrete/train/shard_0029 \
  --residual_source true_next \
  --physical_source true \
  --guidance dd \
  --t_level 20 \
  --guidance_scale 5 \
  --max_iterations 25 \
  --dd_radius 3 \
  --dd_softness 1.0 \
  --save_images 5 \
  --image_dir ./diffusion_dd
