#!/bin/bash
#SBATCH --job-name=tea-baseline20
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/baseline20-%j.out
#SBATCH --error=logs/baseline20-%j.err

set -e

cd ~/tea-lab/PIWM
module load pytorch/2.8.0

python -u experiments/train_spatial_comparison.py \
  --model baseline \
  --epochs 20 \
  --batch-size 16 \
  --workers 2 \
  --output /blue/iruchkin/anish.mannem/spatial_comparison/baseline_20ep

echo "Baseline training completed."
