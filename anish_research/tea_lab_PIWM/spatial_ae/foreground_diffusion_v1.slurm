#!/bin/bash
#SBATCH --job-name=fg_diff_v1
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24gb
#SBATCH --time=04:00:00
#SBATCH --output=logs/fg_diff_v1_%j.out
#SBATCH --error=logs/fg_diff_v1_%j.err
set -euo pipefail
cd "$HOME/tea-lab/PIWM"
module load pytorch/2.8.0
python spatial_ae/foreground_diffusion_v1.py train --epochs 15 --batch-size 64
python spatial_ae/foreground_diffusion_v1.py eval --batch-size 64 --steps 40
