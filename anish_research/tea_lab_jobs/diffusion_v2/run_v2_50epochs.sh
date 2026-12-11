#!/bin/bash
#SBATCH --job-name=diffv2_50ep
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/home/anish.mannem/tea-lab-jobs/diffusion_v2/v2_50ep_%j.out
#SBATCH --error=/home/anish.mannem/tea-lab-jobs/diffusion_v2/v2_50ep_%j.err

set -euo pipefail

/apps/jupyter/6.5.4/bin/python \
  /home/anish.mannem/tea-lab-jobs/diffusion_v2/diffusion_v2_pilot.py \
  --epochs 50 \
  --batch-size 64 \
  --out /blue/iruchkin/anish.mannem/spatial_comparison/diffusion_v2_50epochs
