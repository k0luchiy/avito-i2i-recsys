_base_ = ["../E-20261220-independent-extra-sources/config.py"]

experiment = dict(
    id="E-20261220-group-affinity",
    hypothesis="H-057",
    owner="koluchiy",
    seed=42,
    baseline="E-20261220-independent-extra-sources",
    status="planned",
    decision=None,
)

ranker = dict(
    group_affinity_features=True,
    dataset_cache="cache/ranker_graph_weighted_2win_T96_fresh0_short24_shortsrc50_arch100_sep_affinity.parquet",
)

multicutoff = dict(
    train_caches={
        -168: dict(
            cache="artifacts/cluster_upload/h057_train_m168_full182.parquet",
            meta="artifacts/cluster_upload/h057_train_m168_full182.parquet.meta.json",
        ),
        -144: dict(
            cache="artifacts/cluster_upload/h057_train_m144_full182.parquet",
            meta="artifacts/cluster_upload/h057_train_m144_full182.parquet.meta.json",
        ),
        -120: dict(
            cache="artifacts/cluster_upload/h057_train_m120_full182.parquet",
            meta="artifacts/cluster_upload/h057_train_m120_full182.parquet.meta.json",
        ),
    },
    val_cache="artifacts/cluster_upload/h057_val_full182.parquet",
    val_meta="artifacts/cluster_upload/h057_val_full182.parquet.meta.json",
    output_dir="artifacts/cluster_runs/E-20261220-group-affinity",
)
