#!/bin/bash
#SBATCH --job-name=collect_discrete
#SBATCH --output=collect_discrete_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32gb
#SBATCH --time=04:00:00
#SBATCH --partition=hpg-default

module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

export SDL_VIDEODRIVER=dummy
export SDL_AUDIODRIVER=dummy

cd /blue/iruchkin/aj.byreddy/tea_lab/PIWM/dynamic/

python collect_discrete.py \
    --n-random 6000 \
    --n-per-controller 3000 \
    --workers 16 \
    --out-dir data/lunar/lunar_discrete/train

