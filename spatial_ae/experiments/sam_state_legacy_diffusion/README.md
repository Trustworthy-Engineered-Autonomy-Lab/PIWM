# SAM-trained spatial AE with original diffusion

HiPerGator job `55190719` reached **91.75% theta satisfaction (367/400)** with the `sam_state` arm. This arm uses a spatial autoencoder trained with cached SAM masks and simulator state labels. The frozen AE feeds the original denoiser and purple-mask guidance. The purple checker selects a candidate against the requested pose and scores its angle against the simulator pose two steps after the source frame (`t+2`). A theta pass is within 0.30 radians.

## Access and required lab inputs

The GitHub checkout contains the pipeline source and launch scripts. Running the commands also requires separately supplied lab data and model artifacts. The paths below describe the original HiPerGator project layout, and another lab member needs read access to those files or a shared copy.

- **Train the pipeline:** Obtain the original frame archive and split, the SAM mask cache or the separate `sam3_ae_experiment` cache generator with SAM 3 weights, and the archived comparison inputs listed in step 3.
- **Replay the reported result:** Obtain the archived run metadata, frozen AE and denoiser checkpoints, test cache, original trajectory archives, and dynamics implementation and checkpoint. The replay reads paths recorded inside the archived plan and cache. Those paths must resolve in the replay environment, even when `PIWM_PROJECT_DIR` points to a different directory.

## Set up on HiPerGator

Run from the HiPerGator experiment directory that contains `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/`. The example assumes the GitHub repository is checked out in its `PIWM/` subdirectory. If your checkout is elsewhere, set `PIWM_LEGACY_AE_CODE` to this README's directory in that checkout. Use the original `.conda_sam3` environment or point `PIWM_SAM3_ENV` at an equivalent CUDA-enabled Python environment.

```bash
cd /blue/iruchkin/liammcglothlin/piwm_diffusion
export PIWM_PROJECT_DIR="$PWD"
export PIWM_LEGACY_AE_CODE="$PIWM_PROJECT_DIR/PIWM/spatial_ae/experiments/sam_state_legacy_diffusion"
export PIWM_SAM3_ENV="$PIWM_PROJECT_DIR/.conda_sam3"
export PIWM_SLURM_ACCOUNT=iruchkin  # Set this to your allocation if different.
```

## Train the pipeline from the lab inputs

### 1. Prepare the SAM masks

Use the original `lunar_train_intrinsic.npz` archive, the split at `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/vae_shape_first_42508780/split_indices.npz`, and the matching precomputed SAM mask cache at `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/sam3_ae/cache_v1`. The cache contains `settings.json`, `complete.json`, `masks.npy`, `found.npy`, and `processed.npy`. The AE trainer checks the archive and split hashes against the cache.

```bash
export PIWM_SAM3_DATA=/path/to/lunar_train_intrinsic.npz
export PIWM_SAM3_SPLIT="/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/vae_shape_first_42508780/split_indices.npz"
export PIWM_SAM_AE_CACHE="/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/sam3_ae/cache_v1"
```

The archived mask generation used SAM 3, the prompt `purple spacecraft with landing legs`, and object confidence `0.2`. To rebuild the cache, use the original `sam3_ae_experiment` package in your HiPerGator project, with `sam3_source/` and `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/sam3/sam3.pt` available. Choose a fresh cache path and wait for the job to complete before training the AE.

```bash
export PIWM_SAM_AE_CACHE="/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/sam3_ae/cache_readme"
sbatch --account="$PIWM_SLURM_ACCOUNT" \
  sam3_ae_experiment/cache_sam3.slurm
```

### 2. Train the SAM state-loss spatial AE

The published AE training entry point is `ae_training/experiment.py`. The command below trains both AE variants from the original experiment. Use the selected checkpoint from the `state_control` arm for `sam_state` diffusion. To use the exact archived AE from the reported result, set `PIWM_SAM_STATE_AE` to the full path listed for that checkpoint in step 3.

```bash
export PIWM_AE_OUT="$PIWM_PROJECT_DIR/checkpoints/sam_ae_readme_$(date +%Y%m%d_%H%M%S)"
sbatch --account="$PIWM_SLURM_ACCOUNT" --partition=hpg-turin --gres=gpu:1 \
  --cpus-per-task=4 --mem=48G --time=24:00:00 \
  --job-name=piwm_sam_ae --output=piwm_sam_ae_%j.log \
  --wrap='export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; exec "$PIWM_SAM3_ENV/bin/python" -u "$PIWM_LEGACY_AE_CODE/ae_training/experiment.py" --data "$PIWM_SAM3_DATA" --split "$PIWM_SAM3_SPLIT" --cache "$PIWM_SAM_AE_CACHE" --out "$PIWM_AE_OUT" --epochs 80 --batch-size 32 --workers 4 --seed 42 --lr 0.0001 --seg-weight 1.0 --pose-power 4.0 --device cuda'
```

After the AE job completes, point diffusion training to its selected checkpoint.

```bash
export PIWM_SAM_STATE_AE="$PIWM_AE_OUT/state_control/best.pt"
```

### 3. Train the original denoiser and evaluate

`run_comparison.slurm` prepares the matched latent caches, trains a denoiser per AE, and evaluates all three arms. It imports training and sampling settings from the archived original runs. The primary `sam_state` result uses that arm’s **final** denoiser checkpoint. The exact path for the archived run is listed in the replay section.

| Input override | Full HiPerGator path used in the original experiment |
| --- | --- |
| `PIWM_LEGACY_CACHE` | `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/spatial_diffusion_mask_51648079/data` |
| `PIWM_LEGACY_DENOISER` | `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/spatial_diffusion_mask_51648079/model/best.pt` |
| `PIWM_LEGACY_EVAL` | `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/spatial_guided_mask_51689478` |
| `PIWM_ORIGINAL_AE` | `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/spatial_minimal_losses_49424346/seed_42/mask_only/best.pt` |
| `PIWM_SAM_STATE_AE` | `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/sam_seg_pose_54524308/state_control/best.pt` |
| `PIWM_SAM_SEG_AE` | `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/sam_seg_pose_54524308/seg_pose/best.pt` |
| `PIWM_SEG_COORD_CACHE` | `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/sam_diffusion_54680736/data` |
| `PIWM_SAM3_CHECKPOINT` (optional SAM scoring) | `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/sam3/sam3.pt` |

Keep the archived `PIWM_SAM_SEG_AE` and `PIWM_SEG_COORD_CACHE` together when substituting the freshly trained **state** AE. The comparison checks that the segmentation arm's calibration belongs to its checkpoint. The saved cache and evaluation also reference the original trajectory archives and the dynamics implementation and checkpoint. Keep those available at the recorded paths.

```bash
export PIWM_LEGACY_SCORE_SAM=0
sbatch --account="$PIWM_SLURM_ACCOUNT" \
  "$PIWM_LEGACY_AE_CODE/run_comparison.slurm"
```

This writes `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/ae_legacy_diffusion_JOBID/`. In its `comparison.csv`, look for `arm=sam_state`, `checker=legacy_purple`, and `output=on_selected`. The 91.75% figure comes from the archived models and benchmark. Use the replay below to check that specific run.

## Replay the archived 91.75% run

The initial comparison job `55187413` finished training the `sam_state` denoiser. Recovery job `55190719` reused it and recorded the 91.75% result. To replay just that arm, use the **original run directory** from job `55187413`. The replay also reads the source trajectories listed inside the saved test cache.

| Archived input | Full HiPerGator path |
| --- | --- |
| Run plan | `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/ae_legacy_diffusion_55187413/plan.json` |
| Arm configuration | `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/ae_legacy_diffusion_55187413/sam_state/arm.json` |
| SAM-trained AE | `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/sam_seg_pose_54524308/state_control/best.pt` |
| Final trained denoiser | `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/ae_legacy_diffusion_55187413/sam_state/model/last.pt` |
| Cache manifest | `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/ae_legacy_diffusion_55187413/sam_state/data/manifest.json` |
| Cached test pairs | `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/ae_legacy_diffusion_55187413/sam_state/data/test.pt` |
| Dynamics implementation | `/blue/iruchkin/liammcglothlin/piwm_diffusion/PIWM/dynamic/old_discrete_dynamics.py` |
| Dynamics checkpoint | `/blue/iruchkin/liammcglothlin/piwm_diffusion/PIWM/dynamic/checkpoints/dynamics_discrete/best.pt` |

```bash
export PIWM_REPLAY_RUN="/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/ae_legacy_diffusion_55187413"
sbatch --account="$PIWM_SLURM_ACCOUNT" --partition=hpg-turin --gres=gpu:1 \
  --cpus-per-task=4 --mem=48G --time=04:00:00 \
  --job-name=piwm_sam_replay --output=piwm_sam_replay_%j.log \
  --wrap='exec "$PIWM_SAM3_ENV/bin/python" -u "$PIWM_LEGACY_AE_CODE/replay_sam_state.py" --run "$PIWM_REPLAY_RUN" --out "$PIWM_PROJECT_DIR/checkpoints/sam_state_replay_${SLURM_JOB_ID}"'
```

Find the result in `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/sam_state_replay_JOBID/summary.json` under `all_pairs → true_future → on_selected`. The archived run recorded `theta_ok = 367`, `n = 400`, and `theta_ok_rate = 0.9175`. The replay uses the purple checker. SAM weights are needed only for mask generation or the optional separate SAM scoring stage.

To repeat the original **comparison recovery** as well, submit `run_recovery.slurm` with `PIWM_LEGACY_PREVIOUS_RUN` pointing to `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/ae_legacy_diffusion_55187413`. That launcher verifies and reuses the completed `original` and `sam_state` denoisers, trains the remaining segmentation arm, and writes results under `/blue/iruchkin/liammcglothlin/piwm_diffusion/checkpoints/ae_legacy_recovery_JOBID/`.
