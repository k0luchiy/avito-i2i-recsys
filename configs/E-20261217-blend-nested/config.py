_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261217-blend-nested",
    hypothesis="H-031",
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
    base_oof="artifacts/cluster_cache/h019_base_oof_scores.npz",
    output_dir="artifacts/cluster_runs/E-20261217-blend-nested",
)

run = dict(
    n_folds=5,
    seed=42,
    bootstrap_samples=2000,
    bootstrap_seed=42,
)

base_models = ["lgb_lambdarank", "lgb_binary", "cat_yetirank", "cat_binary"]

weight_grid = dict(
    lgb_lambdarank=[0.5, 1.0],
    lgb_binary=[0.0, 0.25, 0.5, 1.0],
    cat_yetirank=[0.5, 1.0],
    cat_binary=[0.0, 0.25, 0.5, 1.0],
)
