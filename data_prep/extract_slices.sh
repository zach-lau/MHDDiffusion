#!/bin/bash
#SBATCH --job-name=extract-slices
#SBATCH --time=3:00:00
# Each worker holds one sim (~1-2 GB); main process holds the slices (~2-3 GB peak).
# For a serial run use --cpus-per-task=1 and --mem=6G.
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=extract-slices-%j.out
# Submit from the MHDDiffusion repo root:  sbatch data_prep/extract_slices.sh
set -euo pipefail

module load python/3.13.2
module load scipy-stack/2025a
source /home/zachlau/scratch/testing/.env/bin/activate

REPO_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}
# mykron provides lib.read_config; harmless if it is already pip-installed in the venv
MYKRON_DIR=${MYKRON_DIR:-/home/zachlau/projects/europa/mykron}
export PYTHONPATH=${MYKRON_DIR}:${REPO_DIR}/mykron:${PYTHONPATH:-}

python "${REPO_DIR}/data_prep/extract_slices.py" \
    --exp-root /home/zachlau/projects/europa/pluto-experiments \
    --experiments prior-343 prior-test \
    --mask prior-test \
    --output-dir /home/zachlau/projects/europa/diffusion \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --n-masks 5 --n-lines 1 --thickness 3 --point-radius 10 --seed 0
