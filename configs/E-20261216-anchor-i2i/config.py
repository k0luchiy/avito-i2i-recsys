_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261216-anchor-i2i",
    hypothesis="H-004",
    owner="koluchiy",
    seed=42,
    baseline="E-20261216-baseline-popularity",
    status="planned",
    decision=None,
)

candidates = dict(
    kind="anchor_i2i",
    cutoff_hours=-96,
    snapshot_lag_hours=6,
    window_hours=168,
    max_items_per_user_group=10,
    top_k_candidates=100,
)
ranking = dict(kind="candidate_order")
