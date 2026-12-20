#!/bin/bash
#SBATCH --job-name=avito-h051-prepare
#SBATCH --partition=debug
#SBATCH --cpus-per-task=16
#SBATCH --mem=64000M
#SBATCH --time=01:30:00
#SBATCH --output=artifacts/runs/E-20261220-independent-extra-sources/prepare_slurm_%j.out
#SBATCH --error=artifacts/runs/E-20261220-independent-extra-sources/prepare_slurm_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/s0084/w/pc/projects/AvitoBootcamp_TT}"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

mkdir -p artifacts/runs/E-20261220-independent-extra-sources

PY=/home1/s0084/avito_env2/bin/python

# 1) v2 archive_msg с оптимальным anchor_seed_weight=5.0 (sweep H-052)
"$PY" -u tools/build_archive_msg_ranking.py \
  --config configs/E-20261220-anchor-intent-retrieval/config.py \
  --requests artifacts/cluster_upload/val_requests.parquet \
  --cutoff-hours -96 --top-k 150 --anchor-seed-weight 5.0 \
  --out artifacts/cluster_upload/archive_msg_val_top150_w5.npz

# 2) val-кэш H-051 с двумя независимыми extra-источниками
"$PY" -u tools/evaluate_ranker.py \
  configs/E-20261220-independent-extra-sources/config.py --cache-only

# 2b) полный val-кэш (base + derived v3) для cluster-скриптов
"$PY" -u tools/export_full_cache.py \
  --config configs/E-20261220-independent-extra-sources/config.py \
  --out artifacts/cluster_upload/h051_val_full171.parquet

# 3) ранние отсечки для multi-cutoff (после сборки val-кэша)
"$PY" -u tools/build_multicutoff_caches.py \
  --config configs/E-20261220-independent-extra-sources/config.py \
  --cutoffs -168 -144 -120 --separate-extra-sources \
  --archive-top-k 150 --anchor-seed-weight 5.0 \
  --cache-prefix h051_sep --out-prefix h051_train \
  --reference-meta artifacts/cluster_upload/h051_val_full171.parquet.meta.json
