#!/bin/bash
#SBATCH --job-name=intrinsic_unfrozen
#SBATCH --output=intrinsic_unfrozen_%j.log
#SBATCH --error=intrinsic_unfrozen_%j.err
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/vq

python train_score_intrinsic_unfrozen.py \
  --epochs 100 \
  --max-files 1000 \
  --frames-per-file 16 \
  --batch-size 128 \
  --lr 1e-4 \
  --lambda-c 5.0 \
  --save-dir ./checkpoints/score_intrinsic_unfrozen
