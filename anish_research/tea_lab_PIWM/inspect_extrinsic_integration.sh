#!/usr/bin/env bash
set -euo pipefail
cd "${1:-$HOME/tea-lab/PIWM}"
OUT="${2:-$PWD/extrinsic_integration_inventory.txt}"
{
 echo '=== REPOSITORY ==='; pwd; git rev-parse --short HEAD 2>/dev/null || true
 echo '=== TOP-LEVEL ==='; ls -la | head -65
 echo '=== POSSIBLE EXTRINSIC / DIFFUSION / SAMPLING SOURCES ==='
 find . -type f \( -name '*.py' -o -name '*.yaml' -o -name '*.yml' -o -name '*.slurm' -o -name '*.sh' \) \
   -not -path './.git/*' -not -path '*/__pycache__/*' \
   | grep -Ei 'extrinsic|diffus|sampl|denois|world.model|pipeline|infer|eval' | head -160 || true
 echo '=== CLASS/FUNCTION ENTRY POINTS ==='
 grep -RInE --include='*.py' --exclude-dir='.git' --exclude-dir='__pycache__' \
  'class .*Diffusion|class .*Extrinsic|def (sample|p_sample|ddim_sample|forward|evaluate|load_model)|iteration.?0|num_inference_steps|diffusion_steps' . \
  | head -150 || true
 echo '=== CONFIG / CHECKPOINT REFERENCES ==='
 grep -RInE --include='*.py' --include='*.yaml' --include='*.yml' --include='*.slurm' \
  --exclude-dir='.git' --exclude-dir='__pycache__' \
  'extrinsic|diffusion|checkpoint|ckpt|latent_dim|latent_size' . | head -150 || true
 echo '=== EXISTING SPATIAL CHECKPOINTS ==='
 for p in \
  /blue/iruchkin/anish.mannem/spatial_comparison/spatial_ae_v2_3/v2_3_best.pt \
  /blue/iruchkin/anish.mannem/spatial_comparison/spatial_ae_v2_4/v2_4_best.pt; do
   if [ -f "$p" ]; then ls -lh "$p"; else echo "MISSING: $p"; fi
 done
} > "$OUT" 2>&1
printf 'Saved inventory: %s\n' "$OUT"
