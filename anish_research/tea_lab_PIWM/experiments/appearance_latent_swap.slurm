#!/bin/bash
#SBATCH --job-name=tea-app-swap
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/appearance-swap-%j.out
#SBATCH --error=logs/appearance-swap-%j.err

set -euo pipefail
cd ~/tea-lab/PIWM
module load pytorch/2.8.0
python -u experiments/appearance_latent_swap.py
