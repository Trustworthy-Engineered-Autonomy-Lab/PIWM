#!/bin/bash
#SBATCH --job-name=piwm_silhouette
#SBATCH --output=piwm_silhouette_%j.log
#SBATCH --error=piwm_silhouette_%j.err
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/in-conti

python train_lunar_aadesh_silhouette.py \
  --epochs 5 \
  --max-files 200 \
  --batch-size 32 \
  --num-workers 4 \
  --silhouette-weight 500 \
  --save-dir ./checkpoints/intrinsic_aadesh_silhouette
