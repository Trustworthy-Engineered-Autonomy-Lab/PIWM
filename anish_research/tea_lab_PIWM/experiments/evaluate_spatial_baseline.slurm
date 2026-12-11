#!/bin/bash
#SBATCH --job-name=tea-ae-eval
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/ae-eval-%j.out
#SBATCH --error=logs/ae-eval-%j.err

set -euo pipefail

cd ~/tea-lab/PIWM
module load pytorch/2.8.0

python -u experiments/evaluate_spatial_baseline.py
