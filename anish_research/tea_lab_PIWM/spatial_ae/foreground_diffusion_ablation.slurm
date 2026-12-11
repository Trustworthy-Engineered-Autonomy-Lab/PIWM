#!/bin/bash
#SBATCH --job-name=fg_ablation
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24gb
#SBATCH --time=01:00:00
#SBATCH --output=logs/fg_ablation_%j.out
#SBATCH --error=logs/fg_ablation_%j.err
set -euo pipefail
cd "$HOME/tea-lab/PIWM"
module load pytorch/2.8.0
python spatial_ae/foreground_diffusion_ablation.py --batch-size 64 --steps 40
