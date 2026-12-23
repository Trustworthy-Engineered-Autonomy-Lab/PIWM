#!/bin/bash
#SBATCH --job-name=pure_gd_intrinsic
#SBATCH --output=pure_gd_%j.log
#SBATCH --error=pure_gd_%j.err
#SBATCH --time=02:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/vq

python pure_gd_intrinsic_background.py
