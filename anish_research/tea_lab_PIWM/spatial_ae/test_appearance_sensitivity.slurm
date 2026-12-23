#!/bin/bash
#SBATCH --job-name=appearance_sensitivity
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24gb
#SBATCH --time=00:30:00
#SBATCH --output=logs/appearance_sensitivity_%j.out
#SBATCH --error=logs/appearance_sensitivity_%j.err
set -euo pipefail
cd "$HOME/tea-lab/PIWM"
module load pytorch/2.8.0
python spatial_ae/test_appearance_sensitivity.py --max-samples 512
