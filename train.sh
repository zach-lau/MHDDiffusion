#!/bin/bash
#SBATCH --job-name=edm-train
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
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

nvidia-smi
python "${REPO_DIR}/train.py" \
    --data-dir /home/zachlau/projects/europa/diffusion \
    --train prior-343.npz --val prior-test.npz \
    --out-dir "${OUT_DIR}" \
    --steps 100000 --batch 32 --lr 2e-4 \
    --base-ch 64 --channel-mult 1 2 4 4
