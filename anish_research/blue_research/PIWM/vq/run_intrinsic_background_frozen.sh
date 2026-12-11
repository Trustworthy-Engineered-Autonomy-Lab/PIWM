#!/bin/bash
#SBATCH --job-name=intrinsic_bg_frozen
#SBATCH --output=intrinsic_bg_frozen_%j.log
#SBATCH --error=intrinsic_bg_frozen_%j.err
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/vq

python solution1_intrinsic_background_frozen.py
