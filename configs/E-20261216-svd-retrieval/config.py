_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-20261216-svd-retrieval",
    hypothesis="H-020",
    owner="koluchiy",
    seed=42,
    baseline="E-20261216-graph-2window",
    status="planned",
    decision=None,
)

retrieval = dict(
    input_dir="artifacts/cluster_upload",
    output_dir="artifacts/runs/E-20261216-svd-retrieval",
    rank=64,
    n_iter=4,
    top_k=300,
    item_normalize="l2",
    alpha_anchor=0.5,
    history_weight_col="score",
    bootstrap_samples=2000,
    bootstrap_seed=42,
    seed=42,
)

slurm = dict(
    partition="tesla",
    cpus_per_task=12,
    mem="40G",
    time="01:00:00",
    python="/opt/conda/bin/python3",
)
