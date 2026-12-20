_base_ = ["../E-20261219-archive-retrieval-top100/config.py"]

experiment = dict(
    id="E-20261220-liveness-derived",
    hypothesis="H-053",
    owner="koluchiy",
    seed=42,
    baseline="E-20261219-archive-retrieval-top100",
    status="planned",
    decision=None,
)

ranker = dict(
    derived_features="v5",
)
