#!/bin/bash
#SBATCH --job-name=spatial-ae-eval
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/spatial-ae-eval-%j.out
#SBATCH --error=logs/spatial-ae-eval-%j.err
set -euo pipefail
cd ~/tea-lab/PIWM
module load pytorch/2.8.0
python -u spatial_ae/evaluate_spatial_ae_v2_1.py --batch-size 64 --grid-count 12
