_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261216-baseline-popularity",
    hypothesis="H-001",
    owner="koluchiy",
    seed=42,
    baseline=None,
    status="planned",
    decision=None,
)

# Baseline: популярность объявлений в группе (microcat_id, region_id) по просмотрам
# на снапшоте cutoff = validation_cutoff - snapshot_lag.
baseline = dict(
    kind="group_popularity",
    cutoff_hours=-96,
    snapshot_lag_hours=6,
    score_event_type="view",
    top_n_per_group=1000,
    top_k_candidates=100,
    top_k_output=10,
)
