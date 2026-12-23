#!/bin/bash
#SBATCH --job-name=tea-ae-final
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/ae-final-%j.out
#SBATCH --error=logs/ae-final-%j.err

set -euo pipefail

cd ~/tea-lab/PIWM

module load pytorch/2.8.0

python -u experiments/train_spatial_resume.py \
  --model baseline \
  --epochs 20 \
  --batch-size 16 \
  --workers 2 \
  --lr 1e-4 \
  --resume /blue/iruchkin/anish.mannem/spatial_comparison/recovery/epoch7_best.pt \
  --output /blue/iruchkin/anish.mannem/spatial_comparison/baseline_final_recovery_01
