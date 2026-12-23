#!/bin/bash
#SBATCH --job-name=hard_bg_stress
#SBATCH --output=hard_bg_stress_%j.log
#SBATCH --error=hard_bg_stress_%j.err
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/vq

python evaluate_hard_background_stress.py \
  --scan-trajectories 200 \
  --num-examples 8 \
  --hard-thresh 0.15 \
  --max-iterations 10 \
  --t-level 20 \
  --guidance-scale 1.2 \
  --preserve-weight 10.0 \
  --output-dir ./qualitative_hard_background_stress
