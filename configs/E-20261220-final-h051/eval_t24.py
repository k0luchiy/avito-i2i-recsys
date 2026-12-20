_base_ = ["config.py"]

experiment = dict(
    id="E-20261220-final-h051-t24",
    hypothesis="H-051",
    owner="koluchiy",
    seed=42,
    baseline="E-20261219-recency-retrain",
    status="running",
    decision=None,
)

candidates = dict(
    cutoff_hours=-24,
    extra_ranking=None,
    extra_rankings=[
        dict(
            path="artifacts/t24/short24_rrf_T24_v2.npz",
            top_k=50,
            feature_prefix="shortsrc",
        ),
        dict(
            path="artifacts/t24/archive_msg_T24_w5.npz",
            top_k=100,
            feature_prefix="arch",
        ),
    ],
)

ranker = dict(
    dataset_cache="cache/h051_t24_base.parquet",
)

multicutoff = dict(
    val_cache="artifacts/cluster_upload/h051_t24_full171.parquet",
    val_meta="artifacts/cluster_upload/h051_t24_full171.parquet.meta.json",
    output_dir="artifacts/cluster_runs/E-20261220-final-h051-t24",
)
