#!/bin/bash
#SBATCH --job-name=recon_quality_50
#SBATCH --output=recon_quality_50_%j.log
#SBATCH --error=recon_quality_50_%j.err
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/vq

python evaluate_reconstruction_quality.py \
  --scan-trajectories 200 \
  --num-examples 50 \
  --hard-thresh 0.15 \
  --max-iterations 3 \
  --t-level 5 \
  --guidance-scale 0.25 \
  --preserve-weight 200 \
  --output-dir ./reconstruction_quality_50
