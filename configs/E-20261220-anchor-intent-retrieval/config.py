_base_ = ["../E-20261219-archive-msg-retrieval/config.py"]

experiment = dict(
    id="E-20261220-anchor-intent-retrieval",
    hypothesis="H-052",
    owner="koluchiy",
    seed=42,
    baseline="E-20261219-archive-msg-retrieval",
    status="planned",
    decision=None,
)

probe = dict(
    anchor_seed_weight=5.0,
    out_dir="artifacts/runs/E-20261220-anchor-intent-retrieval",
)
