_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261217-cat-bagging",
    hypothesis="H-033",
    owner="koluchiy",
    seed=42,
    baseline="E-20261217-blend-nested",
    status="planned",
    decision=None,
)

paths = dict(
    cache="artifacts/cluster_cache/pool_v3.parquet",
    meta="artifacts/cluster_cache/pool_v3.parquet.meta.json",
    val_requests="artifacts/cluster_upload/val_requests.parquet",
    val_targets="artifacts/cluster_upload/val_targets.parquet",
    baseline_per_query="artifacts/cluster_cache/per_query_h031.parquet",
    base_oof="artifacts/cluster_cache/h019_base_oof_scores.npz",
    bagging_oof="artifacts/cluster_runs/E-20261217-cat-bagging/oof_scores.npz",
    baseline_h019="artifacts/cluster_cache/per_query.parquet",
    output_dir="artifacts/cluster_runs/E-20261217-cat-bagging",
)

run = dict(
    n_folds=5,
    max_negatives_per_request=50,
    n_jobs=12,
    seed=42,
    bootstrap_samples=2000,
    bootstrap_seed=42,
)

ranker = dict(
    kind="gbdt_ensemble",
    models=[
        dict(
            name="cat_yetirank_s46",
            library="catboost",
            objective="yetirank",
            seed=46,
            num_boost_round=250,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=5.0,
            subsample=0.8,
            rsm=0.8,
            border_count=127,
        ),
        dict(
            name="cat_yetirank_s47",
            library="catboost",
            objective="yetirank",
            seed=47,
            num_boost_round=250,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=5.0,
            subsample=0.8,
            rsm=0.8,
            border_count=127,
        ),
    ],
    blend=dict(kind="zscore_avg", weights=[1.0, 1.0]),
)
