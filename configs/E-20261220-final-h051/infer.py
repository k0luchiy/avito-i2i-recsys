_base_ = ["config.py"]

experiment = dict(
    id="E-20261220-final-h051-infer",
    hypothesis="H-051",
    owner="koluchiy",
    seed=42,
    baseline="E-20261219-multicutoff-top150",
    status="running",
    decision=None,
)

# Тестовые extra-ранжирования для requests.parquet на S=0 (тот же пайплайн,
# что и валидационные, но для тестовых request_id).
candidates = dict(
    extra_ranking=None,
    extra_rankings=[
        dict(
            path="artifacts/cluster_upload/short24_rrf_requests_top100_v2.npz",
            top_k=50,
            feature_prefix="shortsrc",
        ),
        dict(
            path="artifacts/cluster_upload/archive_msg_requests_top150_w5.npz",
            top_k=100,
            feature_prefix="arch",
        ),
    ],
)
