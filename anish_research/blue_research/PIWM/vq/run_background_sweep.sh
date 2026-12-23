#!/bin/bash
#SBATCH --job-name=bg_sweep
#SBATCH --output=bg_sweep_%j.log
#SBATCH --error=bg_sweep_%j.err
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

module purge
module load pytorch/2.8.0
module load gcc/14.2.0
module load swig/4.3.1

cd /blue/iruchkin/anish.mannem/PIWM/vq

for T in 5 8 10
do
    for G in 0.25 0.35 0.50
    do

        OUT="background_sweep_t${T}_g${G}"

        echo "========================================"
        echo "Running t=${T}, guidance=${G}"
        echo "========================================"

        python evaluate_background_tuning.py \
          --scan-trajectories 200 \
          --num-examples 10 \
          --hard-thresh 0.15 \
          --max-iterations 3 \
          --t-level ${T} \
          --guidance-scale ${G} \
          --preserve-weight 25 \
          --output-dir ./${OUT}

    done
done
