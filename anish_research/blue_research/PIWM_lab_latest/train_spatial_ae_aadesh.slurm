#!/bin/bash
#SBATCH --job-name=anish_spatial_ae
#SBATCH --output=/blue/iruchkin/anish.mannem/PIWM_lab_latest/logs/spatial_ae_%j.out
#SBATCH --error=/blue/iruchkin/anish.mannem/PIWM_lab_latest/logs/spatial_ae_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --account=iruchkin

set -euo pipefail

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM_lab_latest
mkdir -p logs checkpoints

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

OUT="checkpoints/spatial_ae_aadesh_${SLURM_JOB_ID}"

python -u train_spatial_ae_aadesh.py \
  --data-root /blue/iruchkin/a.toshniwal/tea_lab/tea_lab/PIWM/dynamic/data/lunar/lunar_discrete/train \
  --out "$OUT" \
  --max-trajectories 5000 \
  --epochs 40 \
  --batch-size 32 \
  --workers 4 \
  --lr 1e-4 \
  --appearance-channels 16 \
  --state-cols 0 1 4 \
  --state-weight 1.0 \
  --near-weight 5.0 \
  --global-weight 1.0 \
  --rgb-weight 0.1 \
  --mask-bce-weight 1.0 \
  --dice-weight 1.0 \
  --boundary-weight 1.0 \
  --moment-weight 0.2 \
  --save-every 5 \
  --seed 42

echo "Finished: $OUT"
echo "Best checkpoint: $OUT/best_iou.pt"
echo "Summary: $OUT/summary.json"
