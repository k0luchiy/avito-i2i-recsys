_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261217-stack-strong-meta",
    hypothesis="H-028",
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
    base_oof="artifacts/cluster_cache/h019_base_oof_scores.npz",
    output_dir="artifacts/cluster_runs/E-20261217-stack-strong-meta",
)

run = dict(
    n_folds=5,
    max_negatives_per_request=50,
    n_jobs=12,
    seed=42,
    bootstrap_samples=2000,
    bootstrap_seed=42,
)

base_models = ["lgb_lambdarank", "lgb_binary", "cat_yetirank", "cat_binary"]

context_cols = [
    "hist_pool_size",
    "n_sources",
    "n_strong_sources",
    "n_hist_i2i_exp",
    "rr_max",
    "rr_sum",
    "rr_loc",
    "rr_grp",
    "q_item_pop_mean",
    "q_item_pop_std",
    "q_item_pop_rank_pct",
    "q_hist_candidates",
    "q_exp_candidates",
    "q_i2i_candidates",
    "in_hist",
    "in_exp",
    "in_i2i",
    "in_loc",
    "in_grp",
]

meta_models = [
    dict(name="meta_lambdarank", objective="lambdarank", rounds=150, lr=0.03, leaves=31),
    dict(name="meta_binary", objective="binary", rounds=150, lr=0.03, leaves=31),
    dict(name="meta_lambdarank_60", objective="lambdarank", rounds=60, lr=0.03, leaves=15),
]
