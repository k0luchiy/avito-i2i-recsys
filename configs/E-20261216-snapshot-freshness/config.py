_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261216-snapshot-freshness",
    hypothesis="H-014",
    owner="koluchiy",
    seed=42,
    baseline="old-snapshot T0-6h",
    status="planned",
    decision=None,
)

freshness = dict(
    cutoff_hours=-96,
    subset_hours=1,
    old_lag_hours=6,
    fresh_lag_hours=1,
    top_k_candidates=100,
    top_n_per_group=1000,
    history_items_per_request=20,
    window_hours=168,
    max_items_per_user_group=10,
    older_window_weight=0.5,
    event_weights={"view": 1.0, "favorite": 2.0, "first_text_message": 4.0},
)
