_base_ = ["../E-20261220-independent-extra-sources/config.py"]

experiment = dict(
    id="E-20261220-final-h051",
    hypothesis="H-051",
    owner="koluchiy",
    seed=42,
    baseline="E-20261219-multicutoff-top150",
    status="running",
    decision=None,
)

ranker = dict(
    models=[
        dict(
            name="lgb_lambdarank",
            library="lightgbm",
            objective="lambdarank",
            seed=42,
            num_boost_round=250,
            learning_rate=0.04,
            num_leaves=63,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
        ),
        dict(
            name="lgb_binary",
            library="lightgbm",
            objective="binary",
            seed=43,
            num_boost_round=250,
            learning_rate=0.04,
            num_leaves=63,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
        ),
    ],
    blend=dict(kind="zscore_avg", weights=[0.75, 0.25]),
)
