#!/bin/bash
#SBATCH --job-name=tea-benchmark
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/benchmark-%j.out
#SBATCH --error=logs/benchmark-%j.err

set -e

cd ~/tea-lab/PIWM
module load pytorch/2.8.0

echo "===== GPU INFORMATION ====="
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "===== BASELINE: FULL EPOCH ====="
/usr/bin/time -p python -u experiments/train_spatial_comparison.py \
  --model baseline \
  --epochs 1 \
  --batch-size 16 \
  --workers 2 \
  --output /blue/iruchkin/anish.mannem/spatial_comparison/baseline_data_init

echo "===== VQ: FULL EPOCH ====="
/usr/bin/time -p python -u experiments/train_spatial_comparison.py \
  --model vq \
  --epochs 1 \
  --batch-size 16 \
  --workers 2 \
  --output /blue/iruchkin/anish.mannem/spatial_comparison/vq_data_init

echo "===== BENCHMARK COMPLETE ====="
