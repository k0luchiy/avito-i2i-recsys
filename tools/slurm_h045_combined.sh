#!/bin/bash
#SBATCH --job-name=avito-h045
#SBATCH --partition=debug
#SBATCH --array=0-2
#SBATCH --cpus-per-task=16
#SBATCH --mem=48000M
#SBATCH --time=01:30:00
#SBATCH --output=artifacts/cluster_runs/E-20261219-liveness-archive-retrieval/slurm_%A_%a.out
#SBATCH --error=artifacts/cluster_runs/E-20261219-liveness-archive-retrieval/slurm_%A_%a.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/s0084/w/pc/projects/AvitoBootcamp_TT}"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

MODELS=(lgb_lambdarank lgb_binary cat_yetirank)
MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
OUT_DIR="artifacts/cluster_runs/E-20261219-liveness-archive-retrieval/${MODEL}"
mkdir -p "$OUT_DIR"

/home1/s0084/avito_env2/bin/python -u tools/cluster_gbdt_ensemble.py \
  --config configs/E-20261219-liveness-archive-retrieval/config.py \
  --only-model "$MODEL" \
  --out-dir "$OUT_DIR" \
  --n-jobs "${SLURM_CPUS_PER_TASK:-16}" \
  "$@"
