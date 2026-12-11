#!/bin/bash
#SBATCH --job-name=tea-gpu-test
#SBATCH --account=iruchkin
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=logs/gpu-test-%j.out
#SBATCH --error=logs/gpu-test-%j.err

echo "Hostname: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"

nvidia-smi

module load pytorch/2.8.0

python - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    x = torch.randn(1024, 1024, device="cuda")
    y = x @ x
    print("GPU computation successful:", y.shape)
else:
    raise RuntimeError("CUDA unavailable in GPU allocation")
PY
