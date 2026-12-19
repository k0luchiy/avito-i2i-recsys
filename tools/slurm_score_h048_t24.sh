#!/bin/bash
#SBATCH --job-name=avito-score-t24
#SBATCH --partition=debug
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000M
#SBATCH --time=00:30:00
#SBATCH --output=artifacts/runs/score_h048_t24/slurm_%j.out
#SBATCH --error=artifacts/runs/score_h048_t24/slurm_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/s0084/w/pc/projects/AvitoBootcamp_TT}"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

MODELS_DIR="${1:-artifacts/models/h048}"
OUT="${2:-artifacts/runs/score_h048_t24/results.json}"
BASELINE="${3:-}"
EXTRA=()
if [ -n "$BASELINE" ]; then EXTRA+=(--baseline "$BASELINE"); fi

mkdir -p "$(dirname "$OUT")"
/home1/s0084/avito_env2/bin/python -u tools/score_models_on_cache.py \
  --cache artifacts/cluster_upload/h050_t24_full161.parquet \
  --models-dir "$MODELS_DIR" \
  --val-requests artifacts/t24/requests.parquet \
  --val-targets artifacts/t24/targets.parquet \
  --out "$OUT" \
  "${EXTRA[@]}"
