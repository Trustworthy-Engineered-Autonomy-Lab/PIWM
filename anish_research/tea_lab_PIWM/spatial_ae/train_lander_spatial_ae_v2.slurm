#!/bin/bash
#SBATCH --job-name=spatial-ae-v2
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/spatial-ae-v2-%j.out
#SBATCH --error=logs/spatial-ae-v2-%j.err
set -euo pipefail
cd ~/tea-lab/PIWM
module load pytorch/2.8.0
python -u spatial_ae/train_lander_spatial_ae_v2.py --epochs 20 --batch-size 64
