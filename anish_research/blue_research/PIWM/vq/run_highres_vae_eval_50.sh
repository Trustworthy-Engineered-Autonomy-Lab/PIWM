#!/bin/bash
#SBATCH --job-name=highres_eval
#SBATCH --output=highres_eval_%j.log
#SBATCH --error=highres_eval_%j.err
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/vq

python evaluate_highres_vae_only.py
