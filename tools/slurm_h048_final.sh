#!/bin/bash
#SBATCH --job-name=avito-h048-final
#SBATCH --partition=debug
#SBATCH --cpus-per-task=16
#SBATCH --mem=80000M
#SBATCH --time=01:00:00
#SBATCH --output=artifacts/cluster_runs/E-20261219-multicutoff-top150/final_slurm_%j.out
#SBATCH --error=artifacts/cluster_runs/E-20261219-multicutoff-top150/final_slurm_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/s0084/w/pc/projects/AvitoBootcamp_TT}"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

/home1/s0084/avito_env2/bin/python -u tools/train_final_ranker.py \
  configs/E-20261219-multicutoff-top150/config.py \
  --models-dir artifacts/models/h048 \
  --multicutoff \
  --base-cache artifacts/cluster_upload/h047_full161.parquet \
  --no-derived
