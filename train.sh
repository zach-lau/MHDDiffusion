#!/bin/bash
#SBATCH --job-name=edm-train
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=edm-train-%j.out
# Submit from the MHDDiffusion repo root:  sbatch train.sh
# Re-submitting with the same OUT_DIR resumes from OUT_DIR/latest.pt.
set -euo pipefail

module load python/3.13.2
module load scipy-stack/2025a
source /home/zachlau/scratch/testing/.env/bin/activate

REPO_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}
OUT_DIR=${OUT_DIR:-/home/zachlau/scratch/diffusion-runs/edm-base}
export PYTHONPATH=${REPO_DIR}:${PYTHONPATH:-}

# --- GPU diagnostics (safe to remove once training starts cleanly)
nvidia-smi -L
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'devices', torch.cuda.device_count()); torch.zeros(1).cuda(); print('cuda tensor ok')" || true
# If the tensor test fails, try pinning CUDA to the slice's MIG UUID:
# export CUDA_VISIBLE_DEVICES=$(nvidia-smi -L | grep -o 'MIG-[0-9a-f-]*' | head -1)

python "${REPO_DIR}/train.py" \
    --data-dir /home/zachlau/projects/europa/diffusion \
    --train prior-343.npz --val prior-test.npz \
    --out-dir "${OUT_DIR}" \
    --steps 100000 --batch 16 --accum 4 --lr 2e-4 \
    --base-ch 64 --channel-mult 1 2 4 4 --bf16
# Still out of memory? add --checkpoint (about 3x less activation memory, ~30% slower)
