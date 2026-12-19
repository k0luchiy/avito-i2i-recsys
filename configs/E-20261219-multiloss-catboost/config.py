_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261219-multiloss-catboost",
    hypothesis="H-042",
    owner="koluchiy",
    seed=42,
    baseline="E-20261218-short-activity",
    status="planned",
    decision=None,
)

paths = dict(
    cache="artifacts/cluster_upload/h040_full117.parquet",
    meta="artifacts/cluster_upload/h040_full117.parquet.meta.json",
    val_requests="artifacts/cluster_upload/val_requests.parquet",
    val_targets="artifacts/cluster_upload/val_targets.parquet",
    baseline_per_query="artifacts/runs/E-20261218-short-activity/per_query.parquet",
    output_dir="artifacts/cluster_runs/E-20261219-multiloss-catboost",
)

run = dict(
    n_folds=5,
    max_negatives_per_request=50,
    n_jobs=16,
    seed=42,
    bootstrap_samples=2000,
    bootstrap_seed=42,
)

ranker = dict(
    kind="gbdt_ensemble",
    models=[
        dict(
            name="cat_querysoftmax",
            library="catboost",
            objective="querysoftmax",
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
            name="cat_pairlogit",
            library="catboost",
            objective="pairlogit",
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
            name="cat_yetirankpairwise",
            library="catboost",
            objective="yetirankpairwise",
            seed=44,
            num_boost_round=250,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=5.0,
            subsample=0.8,
            rsm=0.8,
            border_count=127,
        ),
    ],
    blend=dict(kind="zscore_avg", weights=[1.0, 1.0, 1.0]),
)

blend_eval = dict(
    pool_cache="artifacts/cluster_upload/h040_full117.parquet",
    pool_meta="artifacts/cluster_upload/h040_full117.parquet.meta.json",
    val_requests="artifacts/cluster_upload/val_requests.parquet",
    val_targets="artifacts/cluster_upload/val_targets.parquet",
    baseline_per_query="artifacts/runs/E-20261218-short-activity/per_query.parquet",
    base_oof="artifacts/runs/E-20261218-short-activity/oof_scores.npz",
    new_oofs={
        "cat_querysoftmax": "artifacts/cluster_runs/E-20261219-multiloss-catboost/cat_querysoftmax/oof_scores.npz",
        "cat_pairlogit": "artifacts/cluster_runs/E-20261219-multiloss-catboost/cat_pairlogit/oof_scores.npz",
        "cat_yetirankpairwise": "artifacts/cluster_runs/E-20261219-multiloss-catboost/cat_yetirankpairwise/oof_scores.npz",
    },
    output_dir="artifacts/runs/E-20261219-multiloss-catboost",
    bootstrap_samples=2000,
    bootstrap_seed=42,
    primary_blend="h040_plus_all025",
    blends=[
        dict(
            name="h040_base",
            weights={"lgb_lambdarank": 0.5, "lgb_binary": 0.25, "cat_yetirank": 1.0},
        ),
        dict(
            name="h040_plus_qsm025",
            weights={"lgb_lambdarank": 0.5, "lgb_binary": 0.25, "cat_yetirank": 1.0, "cat_querysoftmax": 0.25},
        ),
        dict(
            name="h040_plus_qsm050",
            weights={"lgb_lambdarank": 0.5, "lgb_binary": 0.25, "cat_yetirank": 1.0, "cat_querysoftmax": 0.5},
        ),
        dict(
            name="h040_plus_pair025",
            weights={"lgb_lambdarank": 0.5, "lgb_binary": 0.25, "cat_yetirank": 1.0, "cat_pairlogit": 0.25},
        ),
        dict(
            name="h040_plus_pair050",
            weights={"lgb_lambdarank": 0.5, "lgb_binary": 0.25, "cat_yetirank": 1.0, "cat_pairlogit": 0.5},
        ),
        dict(
            name="h040_plus_yeti025",
            weights={"lgb_lambdarank": 0.5, "lgb_binary": 0.25, "cat_yetirank": 1.0, "cat_yetirankpairwise": 0.25},
        ),
        dict(
            name="h040_plus_all025",
            weights={
                "lgb_lambdarank": 0.5,
                "lgb_binary": 0.25,
                "cat_yetirank": 1.0,
                "cat_querysoftmax": 0.25,
                "cat_pairlogit": 0.25,
                "cat_yetirankpairwise": 0.25,
            },
        ),
        dict(
            name="h040_plus_all050",
            weights={
                "lgb_lambdarank": 0.5,
                "lgb_binary": 0.25,
                "cat_yetirank": 1.0,
                "cat_querysoftmax": 0.5,
                "cat_pairlogit": 0.5,
                "cat_yetirankpairwise": 0.5,
            },
        ),
        dict(
            name="all6_equal",
            weights={
                "lgb_lambdarank": 1.0,
                "lgb_binary": 1.0,
                "cat_yetirank": 1.0,
                "cat_querysoftmax": 1.0,
                "cat_pairlogit": 1.0,
                "cat_yetirankpairwise": 1.0,
            },
        ),
    ],
)
