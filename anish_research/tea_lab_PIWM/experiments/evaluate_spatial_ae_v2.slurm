#!/bin/bash
#SBATCH --job-name=eval-ae-v2
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/eval-ae-v2-%j.out
#SBATCH --error=logs/eval-ae-v2-%j.err
set -euo pipefail
cd ~/tea-lab/PIWM
module load pytorch/2.8.0
python -u experiments/evaluate_spatial_ae_v2.py
