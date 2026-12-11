#!/bin/bash
#SBATCH --job-name=lander_vae
#SBATCH --output=lander_vae_%j.log
#SBATCH --error=lander_vae_%j.err
#SBATCH --time=08:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/in-conti

python train_lunar_aadesh_lander_weighted.py \
  --epochs 5 \
  --max-files 200 \
  --batch-size 32 \
  --num-workers 4 \
  --bg-dim 32 \
  --consistency-weight 10 \
  --prediction-weight 100 \
  --save-dir ./checkpoints/intrinsic_aadesh_lander_weighted
