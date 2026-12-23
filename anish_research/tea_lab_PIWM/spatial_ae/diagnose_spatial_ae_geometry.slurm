#!/bin/bash
#SBATCH --job-name=spatial-ae-geometry
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/spatial-ae-geometry-%j.out
#SBATCH --error=logs/spatial-ae-geometry-%j.err

set -euo pipefail
cd ~/tea-lab/PIWM
module load pytorch/2.8.0
python -u spatial_ae/diagnose_spatial_ae_geometry.py
