_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261216-loc-popularity",
    hypothesis="H-002",
    owner="koluchiy",
    seed=42,
    baseline="E-20261216-baseline-popularity",
    status="planned",
    decision=None,
)

candidates = dict(
    kind="location_popularity",
    cutoff_hours=-96,
    snapshot_lag_hours=6,
    score_event_type="view",
    top_n_per_group=1000,
    top_k_candidates=100,
)
ranking = dict(kind="candidate_order")
