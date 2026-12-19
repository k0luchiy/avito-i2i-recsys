_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261217-full-negatives",
    hypothesis="H-027",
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
    output_dir="artifacts/cluster_runs/E-20261217-full-negatives",
)

run = dict(
    n_folds=5,
    max_negatives_per_request=100000,
    n_jobs=12,
    seed=42,
    bootstrap_samples=2000,
    bootstrap_seed=42,
)

ranker = dict(
    kind="gbdt_ensemble",
    feature_set="v2",
    derived_features="v3",
    models=[
        dict(
            name="lgb_lambdarank",
            library="lightgbm",
            objective="lambdarank",
            seed=42,
            num_boost_round=250,
            learning_rate=0.04,
            num_leaves=63,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
        ),
        dict(
            name="lgb_binary",
            library="lightgbm",
            objective="binary",
            seed=43,
            num_boost_round=250,
            learning_rate=0.04,
            num_leaves=63,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
        ),
        dict(
            name="cat_yetirank",
            library="catboost",
            objective="yetirank",
            seed=44,
            num_boost_round=250,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=5.0,
            subsample=0.8,
            rsm=0.8,
            border_count=127,
        ),
        dict(
            name="cat_binary",
            library="catboost",
            objective="binary",
            seed=45,
            num_boost_round=250,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=5.0,
            subsample=0.8,
            rsm=0.8,
            border_count=127,
        ),
    ],
    blend=dict(kind="zscore_avg", weights=[1.0, 1.0, 1.0, 1.0]),
)
