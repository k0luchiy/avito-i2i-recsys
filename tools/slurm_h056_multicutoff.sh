#!/bin/bash
#SBATCH --job-name=avito-h056-multicutoff
#SBATCH --partition=debug
#SBATCH --array=0-3
#SBATCH --cpus-per-task=16
#SBATCH --mem=88000M
#SBATCH --time=01:30:00
#SBATCH --output=artifacts/cluster_runs/E-20261220-unfreeze-gbdt/slurm_%A_%a.out
#SBATCH --error=artifacts/cluster_runs/E-20261220-unfreeze-gbdt/slurm_%A_%a.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/s0084/w/pc/projects/AvitoBootcamp_TT}"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

MODELS=(lgb_lambdarank lgb_binary cat_yetirank cat_binary)
MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
OUT_DIR="artifacts/cluster_runs/E-20261220-unfreeze-gbdt/${MODEL}"
mkdir -p "$OUT_DIR"

/home1/s0084/avito_env2/bin/python -u tools/cluster_multicutoff_oof.py \
  --config configs/E-20261220-unfreeze-gbdt/config.py \
  --only-model "$MODEL" \
  --out-dir "$OUT_DIR" \
  --n-jobs "${SLURM_CPUS_PER_TASK:-16}" \
  "$@"
