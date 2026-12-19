#!/bin/bash
#SBATCH --job-name=avito-h026
#SBATCH --partition=debug
#SBATCH --cpus-per-task=12
#SBATCH --mem=40G
#SBATCH --time=01:30:00
#SBATCH --output=artifacts/cluster_runs/E-20261217-neural-listwise/slurm_%j.out
#SBATCH --error=artifacts/cluster_runs/E-20261217-neural-listwise/slurm_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/s0084/w/pc/projects/AvitoBootcamp_TT}"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"

mkdir -p artifacts/cluster_runs/E-20261217-neural-listwise
/home1/s0084/avito_env2/bin/python -u tools/cluster_h026_neural.py \
  --config configs/E-20261217-neural-listwise/config.py \
  --n-jobs "${SLURM_CPUS_PER_TASK:-12}" \
  "$@"
