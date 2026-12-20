_base_ = ["../E-20261220-independent-extra-sources/config.py"]

experiment = dict(
    id="E-20261220-event-type-graph",
    hypothesis="H-054",
    owner="koluchiy",
    seed=42,
    baseline="E-20261220-independent-extra-sources",
    status="planned",
    decision=None,
)

candidates = dict(
    extra_short_graph=dict(
        event_type_features=True,
    ),
    sources=[
        dict(
            kind="user_history",
            top_k_candidates=100,
            fav_weight=5.0,
            recency_weight=3.0,
            count_weight=1.0,
        ),
        dict(
            kind="history_expansion",
            top_k_candidates=100,
            history_items_per_request=20,
            snapshot_lag_hours=0,
            window_hours=168,
            max_items_per_user_group=10,
            fav_boost=2.0,
            chunk_size=4096,
            graph_version="v2",
            event_weights={"view": 1.0, "favorite": 2.0, "first_text_message": 4.0},
            graph_score_col="co_weight",
            older_window_weight=0.5,
        ),
        dict(
            kind="anchor_i2i",
            top_k_candidates=100,
            snapshot_lag_hours=0,
            window_hours=168,
            max_items_per_user_group=10,
            graph_version="v2",
            event_weights={"view": 1.0, "favorite": 2.0, "first_text_message": 4.0},
            graph_score_col="co_weight",
            older_window_weight=0.5,
            event_type_features=True,
        ),
        dict(
            kind="location_popularity",
            top_k_candidates=100,
            snapshot_lag_hours=0,
            score_event_type="view",
            top_n_per_group=1000,
        ),
        dict(
            kind="group_popularity",
            top_k_candidates=100,
            snapshot_lag_hours=0,
            score_event_type="view",
            top_n_per_group=1000,
        ),
    ],
)

ranker = dict(
    dataset_cache="cache/ranker_graph_weighted_2win_T96_fresh0_short24_shortsrc50_arch100_sep_eventtypes.parquet",
)

multicutoff = dict(
    train_caches={
        -168: dict(
            cache="artifacts/cluster_upload/h054_train_m168_full177.parquet",
            meta="artifacts/cluster_upload/h054_train_m168_full177.parquet.meta.json",
        ),
        -144: dict(
            cache="artifacts/cluster_upload/h054_train_m144_full177.parquet",
            meta="artifacts/cluster_upload/h054_train_m144_full177.parquet.meta.json",
        ),
        -120: dict(
            cache="artifacts/cluster_upload/h054_train_m120_full177.parquet",
            meta="artifacts/cluster_upload/h054_train_m120_full177.parquet.meta.json",
        ),
    },
    val_cache="artifacts/cluster_upload/h054_val_full177.parquet",
    val_meta="artifacts/cluster_upload/h054_val_full177.parquet.meta.json",
    output_dir="artifacts/cluster_runs/E-20261220-event-type-graph",
)
