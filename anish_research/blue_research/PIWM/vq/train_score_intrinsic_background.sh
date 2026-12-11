#!/bin/bash
#SBATCH --job-name=intrinsic_bg_score
#SBATCH --output=intrinsic_bg_score_%j.log
#SBATCH --error=intrinsic_bg_score_%j.err
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/vq

python train_score_intrinsic_background.py \
  --vae-checkpoint ../in-conti/checkpoints/intrinsic_aadesh_background_supervised/best.pt \
  --train-dir /blue/iruchkin/a.toshniwal/tea_lab/tea_lab/PIWM/dynamic/data/lunar/lunar_discrete/train \
  --save-dir ./checkpoints/score_intrinsic_background \
  --max-files 1000 \
  --frames-per-file 16 \
  --batch-size 128 \
  --epochs 100 \
  --lr 1e-4 \
  --lambda-c 5.0
