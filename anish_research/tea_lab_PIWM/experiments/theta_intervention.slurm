#!/bin/bash
#SBATCH --job-name=tea-theta-test
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/theta-test-%j.out
#SBATCH --error=logs/theta-test-%j.err
set -euo pipefail
cd ~/tea-lab/PIWM
module load pytorch/2.8.0
python -u experiments/theta_intervention.py
