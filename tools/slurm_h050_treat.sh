#!/bin/bash
#SBATCH --job-name=avito-h050-treat
#SBATCH --partition=debug
#SBATCH --cpus-per-task=16
#SBATCH --mem=88000M
#SBATCH --time=01:30:00
#SBATCH --output=artifacts/cluster_runs/E-20261219-recency-retrain/treat_slurm_%j.out
#SBATCH --error=artifacts/cluster_runs/E-20261219-recency-retrain/treat_slurm_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/s0084/w/pc/projects/AvitoBootcamp_TT}"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

/home1/s0084/avito_env2/bin/python -u tools/train_final_ranker.py \
  configs/E-20261219-recency-retrain/config.py \
  --models-dir artifacts/models/h050_treat \
  --multicutoff \
  --base-cache artifacts/cluster_upload/h047_full161.parquet \
  --extra-cache=-72=artifacts/cluster_upload/h050_t72_full161.parquet \
  --extra-cache=-48=artifacts/cluster_upload/h050_t48_full161.parquet \
  --no-derived
