#!/bin/bash
#SBATCH --job-name=intrinsic_bg_sup
#SBATCH --output=intrinsic_bg_sup_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=06:00:00
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/in-conti

python train_lunar_aadesh_background_supervised.py \
  --epochs 10 \
  --max-files 1000 \
  --batch-size 32 \
  --num-workers 4 \
  --bg-dim 32 \
  --consistency-weight 10 \
  --prediction-weight 10 \
  --save-dir ./checkpoints/intrinsic_aadesh_background_supervised
