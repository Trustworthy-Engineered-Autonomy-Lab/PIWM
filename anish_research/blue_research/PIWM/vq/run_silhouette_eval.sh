#!/bin/bash
#SBATCH --job-name=silhouette_eval
#SBATCH --output=silhouette_eval_%j.log
#SBATCH --error=silhouette_eval_%j.err
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/vq

python evaluate_silhouette_reconstruction.py \
  --scan-trajectories 200 \
  --num-examples 50 \
  --hard-thresh 0.15 \
  --max-iterations 5 \
  --reverse-steps 100 \
  --t-level 10 \
  --guidance-scale 0.5 \
  --preserve-weight 25 \
  --output-dir ./silhouette_reconstruction_eval_50
