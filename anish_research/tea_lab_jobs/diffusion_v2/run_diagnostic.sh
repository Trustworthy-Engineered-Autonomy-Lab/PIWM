#!/bin/bash
#SBATCH --job-name=diffv2_diag
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/home/anish.mannem/tea-lab-jobs/diffusion_v2/diag_%j.out
#SBATCH --error=/home/anish.mannem/tea-lab-jobs/diffusion_v2/diag_%j.err

set -euo pipefail

cd /home/anish.mannem/tea-lab

echo "=== GPU ==="
nvidia-smi

echo "=== PYTHON ==="
which python
python -c "import torch; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"

echo "=== RUNNING DIAGNOSTIC ==="

python PIWM/spatial_ae/foreground_diffusion_v2_diagnostic.py eval \
  --out /blue/iruchkin/anish.mannem/spatial_comparison/foreground_diffusion_v2_diagnostic \
  --batch-size 64 \
  --steps 40 \
  --workers 2

echo "=== DIAGNOSTIC COMPLETE ==="
