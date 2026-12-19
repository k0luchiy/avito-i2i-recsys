_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261219-multicutoff",
    hypothesis="H-046",
    owner="koluchiy",
    seed=42,
    baseline="E-20261219-liveness-archive-retrieval",
    status="planned",
    decision=None,
)

candidates = dict(
    kind="union_priority",
    cutoff_hours=-96,
    top_k_candidates=100,
    extra_ranking=dict(
        path="artifacts/cluster_upload/archive50_short50_rrf_top100.npz",
        top_k=100,
        feature_prefix="shortsrc",
    ),
    extra_short_graph=dict(
        window_hours=24,
        snapshot_lag_hours=0,
        top_k=100,
        history_items_per_request=20,
        max_items_per_user_group=10,
        fav_boost=2.0,
        event_weights={"view": 1.0, "favorite": 2.0, "first_text_message": 4.0},
    ),
    sources=[
        dict(
            kind="user_history",
            top_k_candidates=100,
            fav_weight=5.0,
            recency_weight=3.0,
            count_weight=1.0,
        ),
        dict(
            kind="history_expansion",
            top_k_candidates=100,
            history_items_per_request=20,
            snapshot_lag_hours=0,
            window_hours=168,
            max_items_per_user_group=10,
            fav_boost=2.0,
            chunk_size=4096,
            graph_version="v2",
            event_weights={"view": 1.0, "favorite": 2.0, "first_text_message": 4.0},
            graph_score_col="co_weight",
            older_window_weight=0.5,
        ),
        dict(
            kind="anchor_i2i",
            top_k_candidates=100,
            snapshot_lag_hours=0,
            window_hours=168,
            max_items_per_user_group=10,
            graph_version="v2",
            event_weights={"view": 1.0, "favorite": 2.0, "first_text_message": 4.0},
            graph_score_col="co_weight",
            older_window_weight=0.5,
        ),
        dict(
            kind="location_popularity",
            top_k_candidates=100,
            snapshot_lag_hours=0,
            score_event_type="view",
            top_n_per_group=1000,
        ),
        dict(
            kind="group_popularity",
            top_k_candidates=100,
            snapshot_lag_hours=0,
            score_event_type="view",
            top_n_per_group=1000,
        ),
    ],
)
ranker = dict(
    kind="gbdt_ensemble",
    feature_set="v2",
    derived_features="v3",
    short_activity_windows=[6, 12],
    liveness_features=True,
    dataset_cache="cache/ranker_graph_weighted_2win_T96_fresh0_short24_shortsrc100_shortact_liveness.parquet",
    save_oof=True,
    n_folds=5,
    seed=42,
    max_negatives_per_request=50,
    n_jobs=16,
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
    ],
    blend=dict(kind="zscore_avg", weights=[0.5, 0.25, 1.0]),
)


# --- Зонд нового retrieval-источника (H-044, этап 1) ---
probe = dict(
    cutoff_hours=-96,
    snapshot_lag_hours=0,
    history_filename="history.parquet",
    catalog_filename="catalog.parquet",
    val_requests="artifacts/cluster_upload/val_requests.parquet",
    val_targets="artifacts/cluster_upload/val_targets.parquet",
    baseline_pool="artifacts/cache/ranker_graph_weighted_2win_T96_fresh0_short24_shortsrc50_shortact.parquet",
    top_k=100,
    window_hours=168.0,
    older_window_weight=0.5,
    max_items_per_user_group=10,
    history_items_per_request=20,
    fav_boost=2.0,
    msg_boost=4.0,
    recency_weight=3.0,
    count_weight=1.0,
    weight_mode="log1p",
    degree_norm=False,
    degree_alpha=0.5,
    degree_beta=0.5,
    direction="undirected",
    time_decay_tau_hours=None,
    save_npz=True,
    out_dir="artifacts/runs/E-20261219-archive-msg-retrieval",
)

# --- Этап 2: ранкер на пуле H-040 + top-50 архивно-messaged retrieval ---
paths = dict(
    cache="artifacts/cluster_upload/h045_full161.parquet",
    meta="artifacts/cluster_upload/h045_full161.parquet.meta.json",
    val_requests="artifacts/cluster_upload/val_requests.parquet",
    val_targets="artifacts/cluster_upload/val_targets.parquet",
    baseline_per_query="artifacts/runs/E-20261219-liveness-features/per_query.parquet",
    output_dir="artifacts/cluster_runs/E-20261219-multicutoff",
)
run = dict(
    n_folds=5,
    max_negatives_per_request=50,
    n_jobs=16,
    seed=42,
    bootstrap_samples=2000,
    bootstrap_seed=42,
)
blend_eval = dict(
    pool_cache="artifacts/cluster_upload/h045_full161.parquet",
    pool_meta="artifacts/cluster_upload/h045_full161.parquet.meta.json",
    val_requests="artifacts/cluster_upload/val_requests.parquet",
    val_targets="artifacts/cluster_upload/val_targets.parquet",
    baseline_per_query="artifacts/runs/E-20261219-liveness-features/per_query.parquet",
    new_oofs={
        "lgb_lambdarank": "artifacts/cluster_runs/E-20261219-multicutoff/lgb_lambdarank/oof_scores.npz",
        "lgb_binary": "artifacts/cluster_runs/E-20261219-multicutoff/lgb_binary/oof_scores.npz",
        "cat_yetirank": "artifacts/cluster_runs/E-20261219-multicutoff/cat_yetirank/oof_scores.npz",
    },
    output_dir="artifacts/runs/E-20261219-multicutoff",
    bootstrap_samples=2000,
    bootstrap_seed=42,
    primary_blend="h040_weights",
    blends=[
        dict(name="h040_weights", weights={"lgb_lambdarank": 0.5, "lgb_binary": 0.25, "cat_yetirank": 1.0}),
        dict(name="equal_weights", weights={"lgb_lambdarank": 1.0, "lgb_binary": 1.0, "cat_yetirank": 1.0}),
    ],
)


# --- H-046: multi-cutoff OOF training ---
multicutoff = dict(
    train_cutoffs=[-168, -144, -120],
    train_caches={
        -168: dict(
            cache="artifacts/cluster_upload/h046_train_m168_full161.parquet",
            meta="artifacts/cluster_upload/h046_train_m168_full161.parquet.meta.json",
        ),
        -144: dict(
            cache="artifacts/cluster_upload/h046_train_m144_full161.parquet",
            meta="artifacts/cluster_upload/h046_train_m144_full161.parquet.meta.json",
        ),
        -120: dict(
            cache="artifacts/cluster_upload/h046_train_m120_full161.parquet",
            meta="artifacts/cluster_upload/h046_train_m120_full161.parquet.meta.json",
        ),
    },
    val_cache="artifacts/cluster_upload/h045_full161.parquet",
    val_meta="artifacts/cluster_upload/h045_full161.parquet.meta.json",
    val_requests="artifacts/cluster_upload/val_requests.parquet",
    val_targets="artifacts/cluster_upload/val_targets.parquet",
    baseline_per_query="artifacts/runs/E-20261219-liveness-archive-retrieval/per_query.parquet",
    output_dir="artifacts/cluster_runs/E-20261219-multicutoff",
    max_negatives_per_request=50,
    n_folds=5,
    seed=42,
    bootstrap_samples=2000,
    bootstrap_seed=42,
)

blend_eval = dict(
    pool_cache="artifacts/cluster_upload/h045_full161.parquet",
    pool_meta="artifacts/cluster_upload/h045_full161.parquet.meta.json",
    val_requests="artifacts/cluster_upload/val_requests.parquet",
    val_targets="artifacts/cluster_upload/val_targets.parquet",
    baseline_per_query="artifacts/runs/E-20261219-liveness-archive-retrieval/per_query.parquet",
    new_oofs={
        "lgb_lambdarank": "artifacts/cluster_runs/E-20261219-multicutoff/lgb_lambdarank/oof_scores.npz",
        "lgb_binary": "artifacts/cluster_runs/E-20261219-multicutoff/lgb_binary/oof_scores.npz",
        "cat_yetirank": "artifacts/cluster_runs/E-20261219-multicutoff/cat_yetirank/oof_scores.npz",
    },
    output_dir="artifacts/runs/E-20261219-multicutoff",
    bootstrap_samples=2000,
    bootstrap_seed=42,
    primary_blend="h040_weights",
    blends=[
        dict(name="h040_weights", weights={"lgb_lambdarank": 0.5, "lgb_binary": 0.25, "cat_yetirank": 1.0}),
        dict(name="lgb_lr_yeti", weights={"lgb_lambdarank": 0.5, "cat_yetirank": 1.0}),
        dict(name="equal_weights", weights={"lgb_lambdarank": 1.0, "lgb_binary": 1.0, "cat_yetirank": 1.0}),
    ],
)
