#!/bin/bash
#SBATCH --job-name=bg_tune_test
#SBATCH --output=bg_tune_test_%j.log
#SBATCH --error=bg_tune_test_%j.err
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/vq

python evaluate_background_tuning.py \
  --scan-trajectories 200 \
  --num-examples 10 \
  --hard-thresh 0.15 \
  --max-iterations 5 \
  --t-level 10 \
  --guidance-scale 0.5 \
  --preserve-weight 25 \
  --output-dir ./background_tuning_test
