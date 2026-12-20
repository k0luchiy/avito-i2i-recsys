_base_ = ["../E-20261219-multicutoff-top150/config.py"]

experiment = dict(
    id="E-20261220-blend-methods",
    hypothesis="H-055",
    owner="koluchiy",
    seed=42,
    baseline="E-20261219-multicutoff-top150",
    status="planned",
    decision=None,
)

blend_eval = dict(
    baseline_per_query="artifacts/runs/E-20261219-multicutoff-top150/per_query.parquet",
    output_dir="artifacts/runs/E-20261220-blend-methods",
    primary_blend="h040_zscore",
    blends=[
        dict(
            name="h040_zscore",
            method="zscore_avg",
            weights={"lgb_lambdarank": 0.5, "lgb_binary": 0.25, "cat_yetirank": 1.0},
        ),
        dict(
            name="equal_zscore",
            method="zscore_avg",
            weights={"lgb_lambdarank": 1.0, "lgb_binary": 1.0, "cat_yetirank": 1.0},
        ),
        dict(
            name="h040_rank",
            method="rank_pct",
            weights={"lgb_lambdarank": 0.5, "lgb_binary": 0.25, "cat_yetirank": 1.0},
        ),
        dict(
            name="equal_rank",
            method="rank_pct",
            weights={"lgb_lambdarank": 1.0, "lgb_binary": 1.0, "cat_yetirank": 1.0},
        ),
        dict(
            name="h040_softmax",
            method="softmax_avg",
            weights={"lgb_lambdarank": 0.5, "lgb_binary": 0.25, "cat_yetirank": 1.0},
        ),
        dict(
            name="equal_softmax",
            method="softmax_avg",
            weights={"lgb_lambdarank": 1.0, "lgb_binary": 1.0, "cat_yetirank": 1.0},
        ),
        dict(
            name="binary_heavy_zscore",
            method="zscore_avg",
            weights={"lgb_lambdarank": 0.5, "lgb_binary": 1.0, "cat_yetirank": 0.75},
        ),
        dict(
            name="binary_heavy_rank",
            method="rank_pct",
            weights={"lgb_lambdarank": 0.5, "lgb_binary": 1.0, "cat_yetirank": 0.75},
        ),
    ],
)
