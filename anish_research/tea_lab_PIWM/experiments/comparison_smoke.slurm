#!/bin/bash
#SBATCH --job-name=tea-compare
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/compare-%j.out
#SBATCH --error=logs/compare-%j.err

set -e

cd ~/tea-lab/PIWM
module load pytorch/2.8.0

echo "===== BASELINE ====="

python -u experiments/train_spatial_comparison.py \
  --model baseline \
  --epochs 1 \
  --batch-size 16 \
  --max-batches 5 \
  --output /blue/iruchkin/anish.mannem/spatial_comparison/baseline_smoke

echo "===== VQ MODEL ====="

python -u experiments/train_spatial_comparison.py \
  --model vq \
  --epochs 1 \
  --batch-size 16 \
  --max-batches 5 \
  --output /blue/iruchkin/anish.mannem/spatial_comparison/vq_smoke
