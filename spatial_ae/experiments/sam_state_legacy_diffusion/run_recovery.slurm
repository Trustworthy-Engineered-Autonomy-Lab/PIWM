#!/bin/bash
#SBATCH --job-name=ae_recover
#SBATCH --output=ae_recover_%j.log
#SBATCH --error=ae_recover_%j.err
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
previous="${PIWM_LEGACY_PREVIOUS_RUN:-$project/checkpoints/ae_legacy_diffusion_55187413}"
out="${PIWM_LEGACY_AE_OUT:-$project/checkpoints/ae_legacy_recovery_${SLURM_JOB_ID}}"
sam_checkpoint="${PIWM_SAM3_CHECKPOINT:-$project/checkpoints/sam3/sam3.pt}"
export PATH="$python_env/bin:$PATH"
export PYTHONPATH="$project/sam3_source${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$project"
for path in "$python_env/bin/python" "$code/recover.py" "$previous/plan.json" \
    "$previous/common_initialization.pt" "$previous/original/arm.json" "$previous/sam_state/arm.json"; do
    if [[ ! -f "$path" ]]; then echo "Missing recovery input: $path" >&2; exit 1; fi
done
if [[ "${PIWM_LEGACY_SCORE_SAM:-1}" == 1 && ! -f "$sam_checkpoint" ]]; then
    echo "Missing SAM weights for post-hoc scoring: $sam_checkpoint" >&2; exit 1
fi
echo "Previous run (read-only): $previous"
echo "Recovery output: $out"
"$python_env/bin/python" -u "$code/recover.py" --previous-run "$previous" --out "$out"
if [[ "${PIWM_LEGACY_SCORE_SAM:-1}" == 1 ]]; then
    echo "All historical generation and selection finished. Starting separate evaluation-only SAM scoring."
    node_tmp_root="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
    node_dir=$(mktemp -d "$node_tmp_root/ae_recovery_sam_${SLURM_JOB_ID}_XXXXXX")
    cleanup() { rm -rf -- "$node_dir"; }
    trap cleanup EXIT
    "$python_env/bin/python" -u "$code/stage_checkpoint.py" "$sam_checkpoint" "$node_dir/sam3.pt"
    "$python_env/bin/python" -u "$code/experiment.py" sam-report --out "$out" --sam-checkpoint "$node_dir/sam3.pt"
fi
echo "Finished. Reports/images: $out/ae_legacy_diffusion_results.zip"
