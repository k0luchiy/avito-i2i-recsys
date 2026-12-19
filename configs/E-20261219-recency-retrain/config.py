_base_ = ["../E-20261219-multicutoff-top150/config.py"]

experiment = dict(
    id="E-20261219-recency-retrain",
    hypothesis="H-050",
    owner="koluchiy",
    seed=42,
    baseline="E-20261219-multicutoff-top150",
    status="planned",
    decision=None,
)
