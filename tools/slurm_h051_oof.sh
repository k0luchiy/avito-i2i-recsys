#!/bin/bash
#SBATCH --job-name=avito-h051-oof
#SBATCH --partition=debug
#SBATCH --cpus-per-task=16
#SBATCH --mem=96000M
#SBATCH --time=01:30:00
#SBATCH --output=artifacts/runs/E-20261220-independent-extra-sources/slurm_%j.out
#SBATCH --error=artifacts/runs/E-20261220-independent-extra-sources/slurm_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/s0084/w/pc/projects/AvitoBootcamp_TT}"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

mkdir -p artifacts/runs/E-20261220-independent-extra-sources

/home1/s0084/avito_env2/bin/python -u tools/evaluate_ranker.py \
  configs/E-20261220-independent-extra-sources/config.py "$@"
