#!/bin/bash
#SBATCH --job-name=lunar_v4
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/home/anish.mannem/tea-lab-jobs/logs/v4_%j.out
#SBATCH --error=/home/anish.mannem/tea-lab-jobs/logs/v4_%j.err

set -euo pipefail

export PYTHONPATH="$HOME/.local/tea-lab-deps:/home/anish.mannem/tea-lab/PIWM/diffusion:/home/anish.mannem/tea-lab/PIWM/spatial_ae:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4

python ~/tea-lab-jobs/train_v4_neural.py
