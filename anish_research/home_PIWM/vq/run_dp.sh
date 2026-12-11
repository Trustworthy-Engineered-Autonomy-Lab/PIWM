#!/bin/bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:1
#SBATCH --account=iruchkin
#SBATCH --qos=iruchkin
#SBATCH --mem=32gb
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --job-name=piwm_dp
#SBATCH --output=piwm_dp_%j.log

module purge
module load conda
source $(conda info --base)/etc/profile.d/conda.sh
conda activate piwm

echo "Python: $(which python)"
python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available())"

cd /blue/iruchkin/a.toshniwal/tea_lab/tea_lab/PIWM/vq

python physical_decoderE.py \
  --vq_checkpoint outputs/vq/best_model.pth \
  --ep_checkpoint outputs/ep/best_physical_encoder.pth \
  --export outputs/ep/stage2_export.npz \
  --output_dir outputs/dp_full --epochs 50
