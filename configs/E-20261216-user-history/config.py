_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261216-user-history",
    hypothesis="H-003",
    owner="koluchiy",
    seed=42,
    baseline="E-20261216-baseline-popularity",
    status="planned",
    decision=None,
)

candidates = dict(
    kind="user_history",
    cutoff_hours=-96,
    top_k_candidates=100,
    fav_weight=5.0,
    recency_weight=3.0,
    count_weight=1.0,
)
ranking = dict(kind="candidate_order")
