_base_ = ["../E-20261219-multicutoff-top150/config.py"]

experiment = dict(
    id="E-20261220-independent-extra-sources",
    hypothesis="H-051",
    owner="koluchiy",
    seed=42,
    baseline="E-20261219-multicutoff-top150",
    status="planned",
    decision=None,
)

# Два независимых extra_ranking источника вместо склеенного shortsrc:
# short24 RRF (top-50) и archive_msg_seed_expansion (top-100) с отдельными
# in/rank/rr (+ score/support/max_cnt/co_weight, если они есть в npz).
candidates = dict(
    extra_ranking=None,
    extra_rankings=[
        dict(
            path="artifacts/cluster_upload/short24_rrf_val_top100_v2.npz",
            top_k=50,
            feature_prefix="shortsrc",
        ),
        dict(
            path="artifacts/cluster_upload/archive_msg_val_top150_w5.npz",
            top_k=100,
            feature_prefix="arch",
        ),
    ],
)

ranker = dict(
    dataset_cache="cache/ranker_graph_weighted_2win_T96_fresh0_short24_shortsrc50_arch100_sep_w5.parquet",
)

multicutoff = dict(
    train_caches={
        -168: dict(
            cache="artifacts/cluster_upload/h051_train_m168_full171.parquet",
            meta="artifacts/cluster_upload/h051_train_m168_full171.parquet.meta.json",
        ),
        -144: dict(
            cache="artifacts/cluster_upload/h051_train_m144_full171.parquet",
            meta="artifacts/cluster_upload/h051_train_m144_full171.parquet.meta.json",
        ),
        -120: dict(
            cache="artifacts/cluster_upload/h051_train_m120_full171.parquet",
            meta="artifacts/cluster_upload/h051_train_m120_full171.parquet.meta.json",
        ),
    },
    val_cache="artifacts/cluster_upload/h051_val_full171.parquet",
    val_meta="artifacts/cluster_upload/h051_val_full171.parquet.meta.json",
    output_dir="artifacts/cluster_runs/E-20261220-independent-extra-sources",
)

probe = dict(
    anchor_seed_weight=5.0,
)
