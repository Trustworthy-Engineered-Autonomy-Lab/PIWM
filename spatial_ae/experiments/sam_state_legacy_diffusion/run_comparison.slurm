#!/bin/bash
#SBATCH --job-name=ae_legacy
#SBATCH --output=ae_legacy_%j.log
#SBATCH --error=ae_legacy_%j.err
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
set -euo pipefail
ulimit -c 0
project="${PIWM_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
code="${PIWM_LEGACY_AE_CODE:-$project/spatial_ae/experiments/sam_state_legacy_diffusion}"
python_env="${PIWM_SAM3_ENV:-$project/.conda_sam3}"
old_cache="${PIWM_LEGACY_CACHE:-$project/checkpoints/spatial_diffusion_mask_51648079/data}"
old_model="${PIWM_LEGACY_DENOISER:-$project/checkpoints/spatial_diffusion_mask_51648079/model/best.pt}"
old_evaluation="${PIWM_LEGACY_EVAL:-$project/checkpoints/spatial_guided_mask_51689478}"
seg_cache="${PIWM_SEG_COORD_CACHE:-$project/checkpoints/sam_diffusion_54680736/data}"
original_ae="${PIWM_ORIGINAL_AE:-$project/checkpoints/spatial_minimal_losses_49424346/seed_42/mask_only/best.pt}"
state_ae="${PIWM_SAM_STATE_AE:-$project/checkpoints/sam_seg_pose_54524308/state_control/best.pt}"
seg_ae="${PIWM_SAM_SEG_AE:-$project/checkpoints/sam_seg_pose_54524308/seg_pose/best.pt}"
sam_checkpoint="${PIWM_SAM3_CHECKPOINT:-$project/checkpoints/sam3/sam3.pt}"
out="${PIWM_LEGACY_AE_OUT:-$project/checkpoints/ae_legacy_diffusion_${SLURM_JOB_ID}}"
export PATH="$python_env/bin:$PATH"
export PYTHONPATH="$project/sam3_source${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$project"
for path in "$python_env/bin/python" "$code/experiment.py" "$original_ae" "$state_ae" "$seg_ae" \
    "$old_cache/manifest.json" "$old_model" "$old_evaluation/measurements.json" "$seg_cache/calibration.json"; do
    if [[ ! -f "$path" ]]; then echo "Missing input: $path" >&2; exit 1; fi
done
if [[ "${PIWM_LEGACY_SCORE_SAM:-1}" == 1 && ! -f "$sam_checkpoint" ]]; then
    echo "Missing SAM weights for post-hoc scoring: $sam_checkpoint" >&2; exit 1
fi
echo "Run directory: $out"
echo "Preparing/training/evaluating three frozen AEs with the historical non-SAM diffusion method."
"$python_env/bin/python" -u "$code/experiment.py" run \
    --old-cache "$old_cache" --old-denoiser "$old_model" --old-evaluation "$old_evaluation" \
    --seg-cache "$seg_cache" --original-ae "$original_ae" --state-ae "$state_ae" --seg-ae "$seg_ae" \
    --save-n 8 --encode-batch 64 --out "$out"
if [[ "${PIWM_LEGACY_SCORE_SAM:-1}" == 1 ]]; then
    echo "All generation and purple-based selection finished. Starting separate evaluation-only SAM scoring."
    node_tmp_root="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
    node_dir=$(mktemp -d "$node_tmp_root/ae_legacy_sam_${SLURM_JOB_ID}_XXXXXX")
    cleanup() { rm -rf -- "$node_dir"; }
    trap cleanup EXIT
    "$python_env/bin/python" -u "$code/stage_checkpoint.py" "$sam_checkpoint" "$node_dir/sam3.pt"
    "$python_env/bin/python" -u "$code/experiment.py" sam-report --out "$out" --sam-checkpoint "$node_dir/sam3.pt"
fi
echo "Finished. Reports/images: $out/ae_legacy_diffusion_results.zip"
