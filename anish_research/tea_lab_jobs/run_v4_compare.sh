#!/bin/bash
#SBATCH --job-name=v4_compare
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/home/anish.mannem/tea-lab-jobs/logs/v4_compare_%j.out
#SBATCH --error=/home/anish.mannem/tea-lab-jobs/logs/v4_compare_%j.err

set -euo pipefail
export PYTHONPATH="$HOME/.local/tea-lab-deps:/home/anish.mannem/tea-lab/PIWM/diffusion:/home/anish.mannem/tea-lab/PIWM/spatial_ae:${PYTHONPATH:-}"

python ~/tea-lab-jobs/compare_v4_images.py
