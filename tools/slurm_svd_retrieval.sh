#!/bin/bash
#SBATCH --job-name=avito-svd-retrieval
#SBATCH --partition=tesla
#SBATCH --cpus-per-task=12
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=artifacts/runs/E-20261216-svd-retrieval/slurm-%j.out
#SBATCH --error=artifacts/runs/E-20261216-svd-retrieval/slurm-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/s0084/w/pc/projects/AvitoBootcamp_TT}"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"

mkdir -p artifacts/runs/E-20261216-svd-retrieval
/opt/conda/bin/python3 tools/svd_retrieval_cluster.py \
  --config configs/E-20261216-svd-retrieval/config.py \
  "$@"
