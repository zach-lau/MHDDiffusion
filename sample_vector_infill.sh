#!/bin/bash
#SBATCH --job-name=edm-vec-infill
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=edm-vec-infill-%j.out
# Infill whole vector fields with RePaint: all of v (vx1,vx2,vx3) missing, and all of
# B (Bx1,Bx2,Bx3) missing, each from the remaining channels of one test image.
# Submit from the MHDDiffusion repo root:  sbatch sample_vector_infill.sh
set -euo pipefail

module load python/3.13.2
module load scipy-stack/2025a
source /home/zachlau/scratch/testing/.env/bin/activate

REPO_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}
RUN_DIR=${RUN_DIR:-/home/zachlau/scratch/diffusion-runs/edm-base}
export PYTHONPATH=${REPO_DIR}:${PYTHONPATH:-}

python "${REPO_DIR}/sample_conditional.py" \
    --ckpt "${RUN_DIR}/latest.pt" \
    --data-dir /home/zachlau/projects/europa/diffusion \
    --out-dir "${RUN_DIR}/repaint-vector" \
    --skip-trajectory \
    --missing v B \
    --steps 18 --U 10 --n-samples 3 --bf16
