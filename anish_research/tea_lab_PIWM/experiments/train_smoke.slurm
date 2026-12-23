#!/bin/bash
#SBATCH --job-name=tea-train-smoke
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/train-smoke-%j.out
#SBATCH --error=logs/train-smoke-%j.err

set -e

cd ~/tea-lab/PIWM

module load pytorch/2.8.0

python -u experiments/train_spatial_extrinsic.py \
    --epochs 1 \
    --batch-size 16 \
    --workers 2 \
    --max-batches 5 \
    --output /blue/iruchkin/anish.mannem/spatial_extrinsic_runs/smoke
