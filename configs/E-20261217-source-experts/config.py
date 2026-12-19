_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261217-source-experts",
    hypothesis="H-025",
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
    output_dir="artifacts/cluster_runs/E-20261217-source-experts",
)

run = dict(
    n_folds=5,
    max_neg=50,
    n_jobs=12,
    seed=42,
    bootstrap_samples=2000,
    bootstrap_seed=42,
)

experts = dict(
    blocks=["history", "graph", "pop", "context"],
    models=[
        "exp_history(lambdarank,200,leaves31)",
        "exp_graph(lambdarank,200,leaves31)",
        "exp_pop(lambdarank,200,leaves31)",
        "exp_context(binary,150,leaves15)",
        "full_binary(binary,250,leaves63)",
        "full_lambdarank(lambdarank,250,leaves63)",
    ],
    meta=["meta_lambdarank(150,lr0.03,leaves31)", "meta_binary(150,lr0.03,leaves31)"],
)
