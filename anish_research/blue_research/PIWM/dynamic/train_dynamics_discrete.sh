#!/bin/bash
#SBATCH --job-name=train_dynamics
#SBATCH --output=train_dynamics_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=04:00:00
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1

module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/aj.byreddy/tea_lab/PIWM/dynamic/

python train_dynamics_discrete.py

