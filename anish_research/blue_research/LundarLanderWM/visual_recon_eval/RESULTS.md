# LundarLanderWM Visual Reconstruction Evaluation

Checkpoint:
runs/rotvae_v2/model_best.pt

Evaluation size:
50 visible validation examples

## Results

- Mean lander IoU: 0.9549
- Mean lander area change: 1.73%
- Mean centroid shift: 0.15 px
- Mean background MAE: 0.001409
- Mean background PSNR: 44.72 dB

## Visual observation

The reconstructed lander closely preserves the original body and leg geometry.
The predicted silhouette aligns strongly with the ground-truth silhouette.
Most reconstruction differences occur around high-contrast boundaries such as
terrain edges, flags, and lander edges.

The severe lander blurring observed in the current intrinsic PIWM VAE is not
present to the same extent in this model.

## Important comparison caveat

LundarLanderWM and the intrinsic PIWM model do not currently use exactly the same
input resolution and preprocessing pipeline. Therefore these results are useful
for identifying visual/reconstruction behavior, but should not yet be interpreted
as a strictly controlled architecture benchmark.
