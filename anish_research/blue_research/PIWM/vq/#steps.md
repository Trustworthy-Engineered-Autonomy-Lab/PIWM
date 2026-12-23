

```bash
/blue/iruchkin/anish.mannem/PIWM/
```

or inside the `vq/` folder if this README is only for the intrinsic-background experiments.

````markdown
# Intrinsic PIWM Background-Latent Separation

This repository contains experiments for improving **background preservation in an intrinsic Physically Interpretable World Model (PIWM)** for LunarLander.

The main objective is:

> Modify the lander's physically relevant state during latent-space diffusion while preserving the background terrain and landing-pad structure.

The work evolved through several stages:

1. Train an intrinsic VAE with supervised physical dimensions.
2. Introduce a dedicated background latent.
3. Enforce temporal consistency for the background latent.
4. Supervise the background latent using terrain information.
5. Train a diffusion/score network that modifies only non-background latent dimensions.
6. Evaluate frozen-background diffusion.
7. Detect residual background leakage through the editable latent.
8. Add explicit image-space background-preservation guidance.
9. Compare frozen, unfrozen, and preservation-guided diffusion.

---

# 1. Environment

The experiments were run on UF HiPerGator.

Load the following modules before running the scripts:

```bash
module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1
````

Main working directory:

```bash
cd /blue/iruchkin/anish.mannem/PIWM
```

The LSGM dependency is available at:

```text
/blue/iruchkin/anish.mannem/LSGM
```

The scripts inside `PIWM/vq` use:

```python
sys.path.insert(0, "../../LSGM")
```

---

# 2. Dataset

All experiments use **Aadesh Toshniwal's LunarLander dataset**.

Dataset root:

```text
/blue/iruchkin/a.toshniwal/tea_lab/tea_lab/PIWM/dynamic/data/lunar/lunar_discrete/train
```

Example trajectory data contains:

```text
image
state
lander_raw
action
reward
terrain_y
...
```

Typical shapes:

```text
image       -> (T, 96, 128, 3)
state       -> (T, 8)
lander_raw  -> (T, 6)
```

The physical state used for the intrinsic VAE is:

```python
state[:, [0, 1, 4]]
```

corresponding to:

```text
x
y
theta
```

---

# 3. Original Intrinsic Latent

The intrinsic VAE uses a 128-dimensional latent space.

Originally:

```text
0:3      -> physical state
3:128    -> unconstrained latent
```

The physical dimensions are supervised to represent:

```text
x
y
theta
```

---

# 4. Proposed Latent Decomposition

The latent was divided into three parts:

```text
0:3       -> physical latent
3:96      -> editable visual latent
96:128    -> background latent
```

Therefore:

```text
physical dimensions   = 3
editable dimensions   = 93
background dimensions = 32
total latent          = 128
```

The goal is to modify only the editable latent during diffusion while keeping the background latent unchanged.

---

# 5. Baseline Intrinsic VAE

The first step was to train an intrinsic VAE on Aadesh's LunarLander dataset.

Script:

```text
in-conti/train_lunar_aadesh_baseline.py
```

Run:

```bash
cd /blue/iruchkin/anish.mannem/PIWM/in-conti

python train_lunar_aadesh_baseline.py
```

Best checkpoint:

```text
checkpoints/intrinsic_aadesh_baseline/best.pt
```

Best training loss:

```text
750.8411
```

The baseline reconstructed the terrain reasonably well, although the lander remained somewhat blurry.

---

# 6. Temporal Background Consistency

The next step introduced a dedicated background latent:

```text
z_bg = z[:, 96:128]
```

The assumption is that the terrain/background is constant across frames of the same trajectory.

Therefore, pairs of frames from the same trajectory were encouraged to have similar background latents.

Script:

```text
in-conti/train_lunar_aadesh_background.py
```

The loss includes:

```text
VAE reconstruction loss
+
KL divergence
+
physical-state supervision
+
background temporal-consistency loss
```

Best checkpoint:

```text
in-conti/checkpoints/intrinsic_aadesh_background/best.pt
```

Representative final training values:

```text
Total loss       = 642.1910
Reconstruction   = 536.4890
KLD              = 79.8509
State loss       = 0.02525
BG consistency   = 0.06052
```

---

# 7. Background-Latent Evaluation

The background latent was evaluated using same-trajectory and different-trajectory pairs.

Script:

```text
in-conti/evaluate_background_latent.py
```

Run:

```bash
cd /blue/iruchkin/anish.mannem/PIWM/in-conti

python evaluate_background_latent.py
```

Temporal-only model results:

```text
Same-trajectory distance      = 0.203
Different-trajectory distance = 3.223
Ratio                         = 0.063
```

This showed that the background representation was highly stable within a trajectory.

However, latent-swapping experiments showed that the terrain was still partially represented outside the dedicated background latent.

---

# 8. Terrain-Supervised Background Latent

To explicitly force terrain information into the background latent, the model was additionally supervised using `terrain_y`.

Only the varying terrain dimensions were used:

```text
terrain indices:
[0, 1, 2, 3, 7, 8, 9, 10]
```

This creates an 8-dimensional terrain target.

Script:

```text
in-conti/train_lunar_aadesh_background_supervised.py
```

The model includes an additional prediction head:

```text
32-D z_bg
   ↓
64
   ↓
32
   ↓
8-D terrain target
```

The training objective includes:

```text
VAE loss
+
temporal background consistency
+
terrain prediction loss
```

Best checkpoint:

```text
in-conti/checkpoints/intrinsic_aadesh_background_supervised/best.pt
```

Representative final values:

```text
Total loss       = 606.2404
Reconstruction   = 524.5154
State loss       = 0.00817
Consistency      = 0.02639
Terrain loss     = 0.03738
```

Background-latent evaluation improved to:

```text
Same-trajectory distance      = 0.1387
Different-trajectory distance = 3.2915
Ratio                         = 0.0421
```

This reduced same-trajectory background variation by roughly 31% relative to the temporal-only model.

---

# 9. Background Latent Swap Visualization

Latent swaps were used to test whether the learned `z_bg` actually influenced terrain reconstruction.

The experiment swaps the background latent between two trajectories while retaining the remaining latent dimensions.

The results showed that terrain features partially transferred with `z_bg`.

This demonstrated that the supervised background latent contains meaningful terrain information, although some redundant background information still remained in the editable latent.

---

# 10. Frozen-Background Score Network

A score network was trained only over the editable portion of the latent:

```text
z_edit = z[:, 3:96]
```

The background latent:

```text
z_bg = z[:, 96:128]
```

is excluded entirely from diffusion.

The score network is conditioned on:

```text
physical latent      = 3 dims
normalized z_bg      = 32 dims
--------------------------------
condition            = 35 dims
```

The diffused latent has:

```text
93 dimensions
```

Training script:

```text
vq/train_score_intrinsic_background.py
```

Run:

```bash
cd /blue/iruchkin/anish.mannem/PIWM/vq

python train_score_intrinsic_background.py
```

Best checkpoint:

```text
vq/checkpoints/score_intrinsic_background/best.pt
```

Final checkpoint metadata:

```text
epoch            = 100
loss             = 0.83631
score_loss       = 0.56728
constraint_loss  = 0.05381
editable_dim     = 93
condition_dim    = 35
lambda_c         = 5.0
```

Normalization files:

```text
edit_mean.npy
edit_std.npy
bg_mean.npy
bg_std.npy
```

---

# 11. Frozen-Background Intrinsic Diffusion

Inference script:

```text
vq/solution1_intrinsic_background_frozen.py
```

During reverse diffusion:

```text
physical latent    -> fixed
editable latent    -> diffused and guided
background latent  -> fixed
```

The decoder receives:

```python
z = torch.cat(
    [
        physical,
        editable,
        background_fixed
    ],
    dim=1
)
```

An explicit check verifies that the background latent never changes:

```python
torch.equal(
    z_background,
    z_background_original
)
```

Run:

```bash
cd /blue/iruchkin/anish.mannem/PIWM/vq

python solution1_intrinsic_background_frozen.py
```

Large-scale evaluation:

```text
Evaluated frames = 6574
```

Background latent drift:

```text
Maximum change = 0.0
Mean change    = 0.0
```

Physical XY success improved over iterations:

```text
Iteration 0   -> 1.2%
Iteration 1   -> 38.3%
Iteration 2   -> 64.4%
Iteration 3   -> 71.9%
Iteration 4   -> 76.6%
Iteration 5   -> 79.8%
Iteration 6   -> 82.6%
Iteration 7   -> 84.7%
Iteration 8   -> 86.2%
Iteration 9   -> 87.4%
Iteration 10  -> 88.4%
```

This demonstrated that physical correction remains effective even when the background latent is completely excluded from diffusion.

---

# 12. Image-Space Background Evaluation

Freezing the latent does not automatically guarantee that the rendered terrain remains unchanged.

The decoder may still store background information inside the editable latent.

Therefore, a separate image-space evaluation was created.

Script:

```text
vq/evaluate_frozen_background_pixels.py
```

The metric excludes the lander region using a purple-object mask.

The union of the initial and final lander masks is dilated, and all remaining pixels are considered background.

Metrics:

```text
Background MAE
Background MSE
Background PSNR
Fraction of background pixels changing by > 0.05
Full-image MAE
XY constraint success
```

100-frame, 3-iteration frozen result:

```text
Background MAE              = 0.00273
Background MSE              = 0.00117
PSNR                        = 30.84 dB
Changed pixels > 0.05       = 0.819%
Full-image MAE              = 0.00770
XY success                  = 44%
```

---

# 13. Unfrozen Baseline

To create a controlled comparison, a second score network was trained using the same VAE but allowing all nonphysical latent dimensions to diffuse.

Architecture:

```text
0:3       -> physical
3:128     -> diffused visual latent
```

Therefore:

```text
diffused dimensions = 125
condition dimensions = 3
```

Training script:

```text
vq/train_score_intrinsic_unfrozen.py
```

Best checkpoint:

```text
vq/checkpoints/score_intrinsic_unfrozen/best.pt
```

Checkpoint metadata:

```text
epoch            = 97
loss             = 0.89151
score_loss       = 0.67370
constraint_loss  = 0.04356
visual_dim       = 125
condition_dim    = 3
lambda_c         = 5.0
```

Evaluation script:

```text
vq/evaluate_unfrozen_background_pixels.py
```

At 3 iterations:

```text
Background MAE            = 0.00287
PSNR                      = 30.24 dB
Changed background pixels = 0.826%
XY success                = 54%
```

At 10 iterations:

```text
Background MAE            = 0.00465
Background MSE            = 0.00266
PSNR                      = 26.82 dB
Changed background pixels = 1.066%
XY success                = 77%
```

---

# 14. Discovery: Background Leakage

A 10-iteration evaluation revealed an important limitation.

Frozen-background-only result:

```text
Background MAE = 0.00611
PSNR           = 25.06 dB
XY success     = 76%
```

Unfrozen result:

```text
Background MAE = 0.00465
PSNR           = 26.82 dB
XY success     = 77%
```

Although:

```text
z_bg change = exactly 0
```

the rendered terrain still changed.

This means that some background information remained encoded inside:

```text
z_edit = z[:, 3:96]
```

In other words:

```text
freezing z_bg alone != complete background disentanglement
```

This was identified as **background leakage through the editable latent**.

---

# 15. Background-Preservation Guidance

To address the leakage, an additional image-space background preservation term was added during reverse diffusion.

New guidance objective:

```text
total guidance loss
=
physical XY constraint loss
+
lambda_bg * background preservation loss
```

The preservation term compares the current decoded image with the original VAE reconstruction while excluding the lander region.

Conceptually:

```text
                    ┌── XY physical guidance
editable latent ────┤
                    └── background preservation guidance

background latent ───── frozen
```

The implementation uses:

```text
lambda_bg = 10.0
```

Script:

```text
vq/evaluate_frozen_background_preserved.py
```

The preservation loss is:

```python
squared_difference = (
    current_img - reference_img
) ** 2

background_loss = (
    squared_difference
    * background_mask
).sum() / denominator
```

The combined guidance is:

```python
total_guidance_loss = (
    constraint_loss
    + BG_GUIDANCE_WEIGHT
    * bg_loss
)
```

The gradient is applied only to the editable latent.

The reference image remains the original VAE reconstruction during every iteration.

---

# 16. Final 10-Iteration Results

Evaluation setup:

```text
Frames             = 100
Correction steps   = 10
Diffusion levels   = 21 unique timesteps
T_LEVEL            = 20
```

Final comparison:

| Method                    |     BG MAE ↓ |     BG MSE ↓ |       PSNR ↑ | BG pixels changed >0.05 ↓ | XY success ↑ |
| ------------------------- | -----------: | -----------: | -----------: | ------------------------: | -----------: |
| Frozen only               |     0.006108 |     0.003926 |     25.06 dB |                    1.269% |          76% |
| Unfrozen                  |     0.004648 |     0.002661 |     26.82 dB |                    1.066% |          77% |
| **Frozen + preservation** | **0.000890** | **0.000089** | **41.60 dB** |                **0.399%** |      **80%** |

The final preservation-guided model achieved:

```text
Background MAE = 0.0008899
Background MSE = 8.92e-05
PSNR           = 41.60 dB
Changed BG     = 0.399%
Full-image MAE = 0.00600
```

Physical-state correction:

```text
Initial X error = 0.10877
Final X error   = 0.03405

Initial Y error = 0.16573
Final Y error   = 0.03271

Final XY success = 80%
```

Compared with frozen-background-only diffusion:

```text
Background MAE:
0.006108 -> 0.000890

Background MSE:
0.003926 -> 0.000089

PSNR:
25.06 dB -> 41.60 dB

Changed background pixels:
1.269% -> 0.399%

XY success:
76% -> 80%
```

---

# 17. Qualitative Results

Qualitative examples are stored in:

```text
vq/background_pixel_evaluation_bg_preserved_iter10/
```

Example files:

```text
comparison_00.png
comparison_01.png
comparison_02.png
comparison_03.png
comparison_04.png
comparison_05.png
comparison_06.png
comparison_07.png
```

Each visualization shows:

```text
Original
Initial reconstruction
Frozen BG + preservation
```

The final outputs show that the lander position/orientation changes while:

```text
terrain contour
landing pad
sky/background
```

remain visually stable.

Several examples achieve:

```text
BG MAE < 0.001
PSNR > 40 dB
```

with some individual examples exceeding:

```text
PSNR = 50 dB
```

---

# 18. Reproducing the Experiments

## Step 1 — load environment

```bash
module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1
```

---

## Step 2 — train baseline intrinsic VAE

```bash
cd /blue/iruchkin/anish.mannem/PIWM/in-conti

python train_lunar_aadesh_baseline.py
```

---

## Step 3 — train temporal background VAE

```bash
python train_lunar_aadesh_background.py
```

---

## Step 4 — train terrain-supervised background VAE

```bash
python train_lunar_aadesh_background_supervised.py
```

Expected checkpoint:

```text
checkpoints/intrinsic_aadesh_background_supervised/best.pt
```

---

## Step 5 — train frozen-background score model

```bash
cd /blue/iruchkin/anish.mannem/PIWM/vq

python train_score_intrinsic_background.py
```

Expected checkpoint:

```text
checkpoints/score_intrinsic_background/best.pt
```

---

## Step 6 — run frozen-background inference

```bash
python solution1_intrinsic_background_frozen.py
```

Expected result file:

```text
results_solution1_intrinsic_background_frozen.npy
```

---

## Step 7 — evaluate frozen-background image distortion

```bash
python evaluate_frozen_background_pixels.py
```

Outputs:

```text
background_pixel_evaluation/
```

---

## Step 8 — train unfrozen baseline

```bash
python train_score_intrinsic_unfrozen.py
```

Expected checkpoint:

```text
checkpoints/score_intrinsic_unfrozen/best.pt
```

---

## Step 9 — evaluate unfrozen baseline

```bash
python evaluate_unfrozen_background_pixels.py
```

Outputs:

```text
background_pixel_evaluation_unfrozen/
```

---

## Step 10 — run final preservation-guided evaluation

```bash
python evaluate_frozen_background_preserved.py
```

Outputs:

```text
background_pixel_evaluation_bg_preserved_iter10/
```

---

# 19. SLURM Example

Example HiPerGator submission script:

```bash
#!/bin/bash
#SBATCH --job-name=bg_preserved_i10
#SBATCH --output=bg_preserved_i10_%j.log
#SBATCH --error=bg_preserved_i10_%j.err
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/vq

python evaluate_frozen_background_preserved.py
```

Submit:

```bash
sbatch evaluate_frozen_background_preserved.sh
```

Check running jobs:

```bash
squeue -u $USER
```

Check completed job:

```bash
sacct -j JOBID \
--format=JobID,JobName,State,Elapsed,ExitCode
```

Inspect output:

```bash
tail -100 bg_preserved_i10_JOBID.log
```

---

# 20. Main Conclusion

The experiments show that simply freezing a dedicated background latent is not sufficient for complete image-space background preservation.

Although:

```text
z_bg remained exactly unchanged
```

background information still leaked into the editable latent.

The final approach therefore combines:

```text
1. physically interpretable latent dimensions
2. dedicated background latent
3. temporal background consistency
4. terrain supervision
5. frozen background during diffusion
6. physical-state guidance
7. image-space background-preservation guidance
```

The final model simultaneously achieves:

```text
strong physical-state correction
+
zero background-latent drift
+
very low rendered-background distortion
```

Final controlled 10-iteration result:

```text
Background MAE      = 0.00089
Background PSNR     = 41.60 dB
Changed BG pixels   = 0.399%
XY success          = 80%
```

A separate larger-scale frozen-background experiment achieved:

```text
6574 evaluated frames
z_bg max change = 0.0
z_bg mean change = 0.0
XY success @ iteration 10 = 88.4%
```

---

# 21. Current Status

Completed:

```text
[✓] Intrinsic baseline VAE
[✓] Background latent split
[✓] Temporal background consistency
[✓] Terrain-supervised background latent
[✓] Background latent evaluation
[✓] Background latent swaps
[✓] Frozen-background score model
[✓] Frozen-background diffusion
[✓] Large-scale physical-state evaluation
[✓] Image-space background evaluation
[✓] Unfrozen ablation baseline
[✓] Long-horizon leakage diagnosis
[✓] Background-preservation guidance
[✓] Final 10-iteration controlled evaluation
[✓] Qualitative visualization
```

Potential future work:

```text
[ ] lambda_bg ablation
[ ] evaluate more test trajectories
[ ] directly quantify terrain information in z_edit
[ ] stronger VAE-level disentanglement
[ ] jointly train background preservation
[ ] extend from x/y to x/y/theta guidance
[ ] evaluate generalization to new terrains
```

---

# Repository Structure

Relevant files:

```text
PIWM/
│
├── in-conti/
│   ├── train_lunar_aadesh_baseline.py
│   ├── train_lunar_aadesh_background.py
│   ├── train_lunar_aadesh_background_supervised.py
│   └── evaluate_background_latent.py
│
├── vq/
│   ├── train_score_intrinsic_background.py
│   ├── train_score_intrinsic_unfrozen.py
│   ├── solution1_intrinsic_background_frozen.py
│   ├── evaluate_frozen_background_pixels.py
│   ├── evaluate_unfrozen_background_pixels.py
│   ├── evaluate_frozen_background_preserved.py
│   │
│   ├── checkpoints/
│   │   ├── score_intrinsic_background/
│   │   └── score_intrinsic_unfrozen/
│   │
│   ├── background_pixel_evaluation/
│   ├── background_pixel_evaluation_unfrozen/
│   └── background_pixel_evaluation_bg_preserved_iter10/
│
└── dynamic/
    └── checkpoints/
        └── dynamics_discrete/
```

---

# Summary

The final method separates the latent representation into physical, editable, and background components and protects the scene background at two levels:

```text
Latent level:
background dimensions are never diffused.

Image level:
background reconstruction changes are penalized during guidance.
```

This combination allows the lander to move toward a physically desired state while keeping the terrain visually stable.

````



