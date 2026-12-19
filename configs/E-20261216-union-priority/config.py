_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261216-union-priority",
    hypothesis="H-005",
    owner="koluchiy",
    seed=42,
    baseline="E-20261216-user-history",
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
            kind="anchor_i2i",
            top_k_candidates=100,
            snapshot_lag_hours=6,
            window_hours=168,
            max_items_per_user_group=10,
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
ranking = dict(kind="priority_order")
