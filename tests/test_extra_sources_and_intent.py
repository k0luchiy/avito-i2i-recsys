from pathlib import Path

import numpy as np
import polars as pl

from evaluate_ranker import (
    _cache_signature,
    _extra_ranking_cfgs,
    _load_extra_ranking,
)
from probe_new_retrieval import _build_seed_table
from cluster_multicutoff_oof import _sample_extra_pool_meta
from cluster_eval_lib import Pool
from evaluate_blend_config import _blend, _rank_pct, _softmax_by_query
from avito_i2i.snapshots.i2i import build_i2i_graph, build_i2i_graph_weighted
from avito_i2i.snapshots.raw_graph import build_raw_history_graph

US_PER_HOUR = 3600 * 1_000_000


def _catalog_with_items(n: int = 12) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "item_id": list(range(1, n + 1)),
            "microcat_id": [10] * n,
            "location_id": [100] * n,
            "region_id": [7] * n,
        }
    )


def _history(rows) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "user_id": pl.Int64,
            "item_id": pl.Int64,
            "event_type": pl.Utf8,
            "event_time_offset_us": pl.Int64,
            "microcat_id": pl.Int64,
            "location_id": pl.Int64,
            "region_id": pl.Int64,
        },
        orient="row",
    )


def test_graphs_keep_favorite_over_older_recent_views(tmp_path: Path):
    catalog = _catalog_with_items(12)
    rows = []
    # user1: 12 свежих view (item1..item12 по возрастанию времени) и старый
    # favorite item2; при max_items=10 старый favorite не должен вытесняться.
    for i in range(1, 13):
        rows.append((1, i, "view", -(13 - i) * US_PER_HOUR, 10, 100, 7))
    rows.append((1, 2, "favorite", -11 * US_PER_HOUR, 10, 100, 7))
    history = _history(rows)
    path = tmp_path / "history.parquet"
    history.write_parquet(path)

    g_v1 = build_i2i_graph(
        path,
        catalog,
        snapshot_cutoff_us=0,
        window_hours=24,
        max_items_per_user_group=10,
        anchor_item_ids=[12],
    )
    pairs_v1 = {(int(a), int(b)) for a, b in g_v1.select(["anchor_item_id", "item_id"]).rows()}
    assert (12, 2) in pairs_v1

    g_w = build_i2i_graph_weighted(
        path,
        catalog,
        snapshot_cutoff_us=0,
        window_hours=24,
        max_items_per_user_group=10,
        anchor_item_ids=[12],
        older_window_weight=0.0,
    )
    pairs_w = {(int(a), int(b)) for a, b in g_w.select(["anchor_item_id", "item_id"]).rows()}
    assert (12, 2) in pairs_w

    g_raw = build_raw_history_graph(
        path,
        0,
        window_hours=24,
        max_items_per_user_group=10,
        anchor_item_ids=[12],
        older_window_weight=0.0,
    )
    pairs_raw = {(int(a), int(b)) for a, b in g_raw.select(["anchor_item_id", "item_id"]).rows()}
    assert (12, 2) in pairs_raw


def test_load_extra_ranking_optional_arrays_and_multi_cfg(tmp_path: Path):
    p = tmp_path / "arch.npz"
    np.savez_compressed(
        p,
        request_ids=np.asarray(["r1", "r2"], dtype=object),
        items=np.array([[1, 2, -1], [3, -1, -1]], dtype=np.int32),
        scores=np.array([[0.5, 0.2, 0.0], [0.9, 0.0, 0.0]], dtype=np.float32),
        support=np.array([[2, 1, 0], [3, 0, 0]], dtype=np.float32),
        max_cnt=np.array([[4, 2, 0], [5, 0, 0]], dtype=np.float32),
        co_weight=np.array([[8.0, 3.0, 0.0], [9.0, 0.0, 0.0]], dtype=np.float32),
    )
    req = pl.DataFrame({"request_id": ["r1", "r2"]})
    rankings, feat = _load_extra_ranking(
        {"path": str(p), "top_k": 10, "feature_prefix": "arch"}, req
    )
    assert rankings == {"r1": [1, 2], "r2": [3]}
    assert feat.columns == [
        "request_id",
        "item_id",
        "arch_rank",
        "arch_score",
        "arch_support",
        "arch_max_cnt",
        "arch_co_weight",
    ]
    assert feat.filter(pl.col("item_id") == 1)["arch_score"].to_list() == [0.5]
    assert feat.filter(pl.col("item_id") == 2)["arch_support"].to_list() == [1.0]

    cfgs = _extra_ranking_cfgs(
        {
            "extra_rankings": [
                {"path": "a.npz", "feature_prefix": "short"},
                {"path": "b.npz", "feature_prefix": "arch"},
            ]
        }
    )
    assert [c["feature_prefix"] for c in cfgs] == ["short", "arch"]
    assert len(_extra_ranking_cfgs({"extra_ranking": {"path": "x.npz"}})) == 1

    # Старый npz без optional-массивов должен читаться без падения.
    p_old = tmp_path / "old.npz"
    np.savez_compressed(
        p_old,
        request_ids=np.asarray(["r1"], dtype=object),
        items=np.array([[7, -1]], dtype=np.int32),
    )
    rankings_old, feat_old = _load_extra_ranking(
        {"path": str(p_old), "top_k": 5, "feature_prefix": "shortsrc"}, req
    )
    assert rankings_old == {"r1": [7]}
    assert list(feat_old.columns) == ["request_id", "item_id", "shortsrc_rank"]


def test_cache_signature_includes_extra_rankings_list():
    cand_a = {
        "extra_rankings": [
            {"path": "a.npz", "feature_prefix": "short"},
            {"path": "b.npz", "feature_prefix": "arch"},
        ]
    }
    cand_b = {
        "extra_rankings": [
            {"path": "a.npz", "feature_prefix": "short"},
            {"path": "c.npz", "feature_prefix": "arch"},
        ]
    }
    ranker = {"feature_set": "v2", "derived_features": "v3"}
    sig_a = _cache_signature(cand_a, ranker, -96, {}, {})
    sig_b = _cache_signature(cand_b, ranker, -96, {}, {})
    assert len(sig_a) == 64
    assert sig_a != sig_b
    assert sig_a == _cache_signature(cand_a, ranker, -96, {}, {})


def test_sample_extra_pool_meta_returns_users_and_qidx():
    qidx = np.array([0, 0, 1, 1], dtype=np.int64)
    user = np.array([10, 10, 20, 20], dtype=np.int64)
    rel = np.array([1, 0, 1, 0], dtype=np.int32)
    X = np.arange(4, dtype=np.float32).reshape(-1, 1)
    pool = Pool(qidx, user, np.zeros_like(qidx), rel, X, ["f"])
    Xs, ys, gs, users, qs = _sample_extra_pool_meta(pool, max_neg=1, seed=42)
    assert len(ys) == len(users) == len(qs) == len(Xs)
    assert gs.sum() == len(ys)
    assert set(users.tolist()) == {10, 20}


def test_weighted_graph_event_type_features_split(tmp_path: Path):
    import polars as pl
    from avito_i2i.candidates.expansion import build_history_expansion_table

    catalog = _catalog_with_items(5)
    rows = [
        # user2: view item1 + favorite item2 -> кo-weight 2, favorite-пара.
        (2, 1, "view", -5 * US_PER_HOUR, 10, 100, 7),
        (2, 2, "favorite", -4 * US_PER_HOUR, 10, 100, 7),
        # user3: view item1 + first_text_message item3 -> weight 4, msg-пара.
        (3, 1, "view", -5 * US_PER_HOUR, 10, 100, 7),
        (3, 3, "first_text_message", -4 * US_PER_HOUR, 10, 100, 7),
        # user4: view item1 + view item4 -> чистая view-пара.
        (4, 1, "view", -5 * US_PER_HOUR, 10, 100, 7),
        (4, 4, "view", -4 * US_PER_HOUR, 10, 100, 7),
    ]
    history = _history(rows)
    path = tmp_path / "hist_split.parquet"
    history.write_parquet(path)

    g = build_i2i_graph_weighted(
        path,
        catalog,
        snapshot_cutoff_us=0,
        window_hours=24,
        max_items_per_user_group=10,
        anchor_item_ids=[1],
        older_window_weight=0.0,
        event_type_features=True,
    )
    got = {
        int(r["item_id"]): r
        for r in g.filter(pl.col("anchor_item_id") == 1).iter_rows(named=True)
    }
    assert got[2]["co_fav_weight"] == 2.0
    assert got[2]["co_msg_weight"] == 0.0 and got[2]["co_view_weight"] == 0.0
    assert got[3]["co_msg_weight"] == 4.0
    assert got[4]["co_view_weight"] == 1.0
    for item_id, row in got.items():
        assert abs(
            row["co_weight"]
            - (row["co_msg_weight"] + row["co_fav_weight"] + row["co_view_weight"])
        ) < 1e-9

    # expansion table должна сохранять exp_max_co_weight
    req = pl.DataFrame(
        {
            "request_id": ["r1"],
            "user_id": [2],
            "anchor_item_id": [5],
            "anchor_view_offset_us": [0],
            "anchor_microcat_id": [10],
            "anchor_region_id": [7],
        }
    )
    msg = pl.DataFrame(
        {"user_id": pl.Series([], dtype=pl.Int64), "item_id": pl.Series([], dtype=pl.Int64)}
    )
    exp, _ = build_history_expansion_table(
        path,
        catalog,
        req,
        msg,
        cutoff_us=0,
        top_k=10,
        snapshot_lag_hours=0,
        window_hours=24,
        max_items_per_user_group=10,
        graph_version="v2",
        graph_score_col="co_weight",
        older_window_weight=0.0,
    )
    assert "exp_max_co_weight" in exp.columns
    assert exp.height > 0
    assert float(exp["exp_max_co_weight"].max()) > 0


def test_blend_methods_rank_and_softmax():
    qidx = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    a = np.array([0.9, 0.1, 0.5, 1.0, 0.0, 0.5], dtype=np.float32)
    b = np.array([0.2, 0.8, 0.4, 0.1, 0.9, 0.5], dtype=np.float32)
    rp = _rank_pct(qidx, a)
    np.testing.assert_allclose(rp[:3], [1.0, 1 / 3, 2 / 3])
    np.testing.assert_allclose(rp[3:], [1.0, 1 / 3, 2 / 3])
    sm = _softmax_by_query(qidx, a)
    np.testing.assert_allclose(sm[:3].sum(), 1.0)
    np.testing.assert_allclose(sm[3:].sum(), 1.0)
    for method in ("zscore_avg", "rank_pct", "softmax_avg"):
        out = _blend(qidx, {"a": a, "b": b}, {"a": 1.0, "b": 1.0}, method=method)
        assert out.shape == a.shape
        assert np.isfinite(out).all()


def test_build_seed_table_anchor_seed_weight(tmp_path: Path):
    history = _history(
        [
            (1, 2, "view", -2 * US_PER_HOUR, 10, 100, 7),
            (1, 3, "favorite", -1 * US_PER_HOUR, 10, 100, 7),
        ]
    )
    path = tmp_path / "history.parquet"
    history.write_parquet(path)
    req = pl.DataFrame(
        {
            "request_id": ["r1"],
            "user_id": [1],
            "anchor_item_id": [1],
            "anchor_view_offset_us": [0],
            "anchor_microcat_id": [10],
            "anchor_region_id": [7],
        }
    )
    seeds = _build_seed_table(
        path,
        req,
        history_items_per_request=20,
        fav_boost=2.0,
        msg_boost=4.0,
        recency_weight=3.0,
        count_weight=1.0,
        anchor_seed_weight=3.5,
    )
    anchor_row = seeds.filter(pl.col("seed_item_id") == 1)
    assert anchor_row.height == 1
    assert float(anchor_row["hw"][0]) == 3.5
