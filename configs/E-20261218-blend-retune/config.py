_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261218-blend-retune",
    hypothesis="H-039",
    owner="koluchiy",
    seed=42,
    baseline="E-20261218-short-source",
    status="planned",
    decision=None,
)

paths = dict(
    cache="artifacts/cache/ranker_graph_weighted_2win_T96_fresh0_short24_shortsrc50.parquet",
    meta="artifacts/cache/ranker_graph_weighted_2win_T96_fresh0_short24_shortsrc50.parquet.meta.json",
    val_requests="artifacts/cluster_upload/val_requests.parquet",
    val_targets="artifacts/cluster_upload/val_targets.parquet",
    baseline_per_query="artifacts/runs/E-20261218-short-source/per_query.parquet",
    base_oof="artifacts/runs/E-20261218-short-source/oof_scores.npz",
    output_dir="artifacts/runs/E-20261218-blend-retune",
)

run = dict(
    n_folds=5,
    seed=42,
    bootstrap_samples=2000,
    bootstrap_seed=42,
)

base_models = ["lgb_lambdarank", "lgb_binary", "cat_yetirank"]

weight_grid = dict(
    lgb_lambdarank=[0.25, 0.5, 0.75, 1.0],
    lgb_binary=[0.0, 0.1, 0.25, 0.5, 1.0],
    cat_yetirank=[0.5, 0.75, 1.0, 1.25],
)
