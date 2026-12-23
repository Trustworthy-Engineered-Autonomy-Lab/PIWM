#!/bin/bash
#SBATCH --job-name=gd_bg_earlystop
#SBATCH --output=gd_bg_earlystop_%j.log
#SBATCH --error=gd_bg_earlystop_%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/vq

python pure_gd_intrinsic_bg_preserve_earlystop.py
