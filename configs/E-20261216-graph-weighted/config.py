_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261216-graph-weighted",
    hypothesis="H-010",
    owner="koluchiy",
    seed=42,
    baseline="E-20261216-ranker-v2",
    status="planned",
    decision=None,
)

candidates = dict(
    kind="union_priority",
    cutoff_hours=-96,
    top_k_candidates=100,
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
            snapshot_lag_hours=6,
            window_hours=168,
            max_items_per_user_group=10,
            fav_boost=2.0,
            chunk_size=4096,
            graph_version="v2",
            event_weights={"view": 1.0, "favorite": 2.0, "first_text_message": 4.0},
            graph_score_col="co_weight",
        ),
        dict(
            kind="anchor_i2i",
            top_k_candidates=100,
            snapshot_lag_hours=6,
            window_hours=168,
            max_items_per_user_group=10,
            graph_version="v2",
            event_weights={"view": 1.0, "favorite": 2.0, "first_text_message": 4.0},
            graph_score_col="co_weight",
        ),
        dict(
            kind="location_popularity",
            top_k_candidates=100,
            snapshot_lag_hours=6,
            score_event_type="view",
            top_n_per_group=1000,
        ),
        dict(
            kind="group_popularity",
            top_k_candidates=100,
            snapshot_lag_hours=6,
            score_event_type="view",
            top_n_per_group=1000,
        ),
    ],
)
ranker = dict(
    kind="lightgbm_lambdarank",
    feature_set="v2",
    n_folds=5,
    seed=42,
    max_negatives_per_request=50,
    num_boost_round=250,
    learning_rate=0.04,
    num_leaves=63,
    min_child_samples=50,
    subsample=0.8,
    colsample_bytree=0.8,
)
