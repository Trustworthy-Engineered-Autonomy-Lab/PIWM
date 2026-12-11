#!/bin/bash
#SBATCH --job-name=diffv2_pilot
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/home/anish.mannem/tea-lab-jobs/diffusion_v2/pilot_%j.out
#SBATCH --error=/home/anish.mannem/tea-lab-jobs/diffusion_v2/pilot_%j.err
set -euo pipefail
python /home/anish.mannem/tea-lab-jobs/diffusion_v2/diffusion_v2_pilot.py --epochs 5 --batch-size 64
