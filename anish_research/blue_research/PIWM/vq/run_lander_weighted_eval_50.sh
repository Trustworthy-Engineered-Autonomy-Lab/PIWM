#!/bin/bash
#SBATCH --job-name=weighted_vae_eval
#SBATCH --output=weighted_vae_eval_%j.log
#SBATCH --error=weighted_vae_eval_%j.err
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/vq

python evaluate_lander_weighted_vae.py \
  --scan-trajectories 200 \
  --num-examples 50 \
  --hard-thresh 0.15 \
  --max-iterations 3 \
  --t-level 5 \
  --guidance-scale 0.25 \
  --preserve-weight 200 \
  --output-dir ./lander_weighted_vae_eval_50
