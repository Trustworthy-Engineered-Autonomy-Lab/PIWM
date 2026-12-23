#!/bin/bash
#SBATCH --job-name=anish_discrete_dyn
#SBATCH --output=anish_discrete_dyn_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=08:00:00
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /home/anish.mannem/PIWM/dynamic

python train_dynamics_discrete_anish.py \
  --epochs 200 \
  --batch-size 256 \
  --num-workers 4 \
  --save-dir ./checkpoints/dynamics_discrete_anish
