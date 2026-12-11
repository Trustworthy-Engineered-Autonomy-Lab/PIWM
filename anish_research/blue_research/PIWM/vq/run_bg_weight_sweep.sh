#!/bin/bash
#SBATCH --job-name=bg_weight_sweep
#SBATCH --output=bg_weight_sweep_%j.log
#SBATCH --error=bg_weight_sweep_%j.err
#SBATCH --time=06:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/vq

for W in 25 50 100 200
do
    OUT="background_weight_${W}_50"

    echo "========================================"
    echo "Running preserve_weight=${W}"
    echo "========================================"

    python evaluate_background_tuning.py \
      --scan-trajectories 200 \
      --num-examples 50 \
      --hard-thresh 0.15 \
      --max-iterations 3 \
      --t-level 5 \
      --guidance-scale 0.25 \
      --preserve-weight ${W} \
      --output-dir ./${OUT}
done
