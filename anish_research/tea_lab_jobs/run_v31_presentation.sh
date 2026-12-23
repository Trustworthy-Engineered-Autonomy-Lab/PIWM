#!/bin/bash
#SBATCH --job-name=v31_600dpi
#SBATCH --partition=hpg-default
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/home/anish.mannem/tea-lab-jobs/logs/v31_600dpi_%j.out
#SBATCH --error=/home/anish.mannem/tea-lab-jobs/logs/v31_600dpi_%j.err

set -euo pipefail

export PYTHONPATH="$HOME/.local/tea-lab-deps:/home/anish.mannem/tea-lab/PIWM/diffusion:/home/anish.mannem/tea-lab/PIWM/spatial_ae:${PYTHONPATH:-}"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=4

python ~/tea-lab-jobs/v31_presentation_600dpi.py
