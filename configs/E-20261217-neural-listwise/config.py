_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261217-neural-listwise",
    hypothesis="H-026",
    owner="koluchiy",
    seed=42,
    baseline="E-20261216-combined-v3-catboost",
    status="planned",
    decision=None,
)

paths = dict(
    cache="artifacts/cluster_cache/pool_v3.parquet",
    meta="artifacts/cluster_cache/pool_v3.parquet.meta.json",
    val_requests="artifacts/cluster_upload/val_requests.parquet",
    val_targets="artifacts/cluster_upload/val_targets.parquet",
    baseline_per_query="artifacts/cluster_cache/per_query.parquet",
    output_dir="artifacts/cluster_runs/E-20261217-neural-listwise",
    h025_oof="artifacts/cluster_runs/E-20261217-source-experts/oof_scores.npz",
    h025_results="artifacts/cluster_runs/E-20261217-source-experts/results.json",
)

run = dict(
    n_folds=5,
    seed=42,
    epochs=12,
    hidden=[128, 64, 32],
    dropout=0.15,
    batch_groups=256,
    lr=1e-3,
    weight_decay=1e-4,
    n_jobs=12,
    bootstrap_samples=2000,
    bootstrap_seed=42,
)
