#!/bin/bash
#SBATCH --job-name=gd_bg_pdf
#SBATCH --output=gd_bg_pdf_%j.log
#SBATCH --error=gd_bg_pdf_%j.err
#SBATCH --time=06:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/vq

python make_pure_gd_bg_comparison_pdf.py
