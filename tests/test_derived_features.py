from pathlib import Path

import polars as pl

from evaluate_ranker import _add_derived_features


def _synthetic_pool() -> tuple[pl.DataFrame, list[str]]:
    cols = {
        "request_id": ["r1"] * 4 + ["r2"] * 4,
        "in_hist": [1, 0, 0, 0, 0, 1, 0, 0],
        "in_exp": [0, 1, 0, 0, 0, 0, 1, 0],
        "in_i2i": [0, 0, 1, 0, 0, 0, 0, 1],
        "in_loc": [0, 0, 0, 1, 1, 0, 0, 0],
        "in_grp": [0, 0, 0, 0, 0, 0, 0, 1],
        "rank_hist": [1, 100000, 100000, 100000, 100000, 2, 100000, 100000],
        "rank_exp": [100000, 1, 100000, 100000, 100000, 100000, 3, 100000],
        "rank_i2i": [100000, 100000, 2, 100000, 100000, 100000, 100000, 1],
        "rank_loc": [100000, 100000, 100000, 1, 2, 100000, 100000, 100000],
        "rank_grp": [100000, 100000, 100000, 100000, 100000, 100000, 100000, 4],
        "hist_score": [6.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0],
        "hist_n_events": [3, 0, 0, 0, 0, 2, 0, 0],
        "hist_pool_size": [5, 5, 5, 5, 3, 3, 3, 3],
        "exp_score": [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0],
        "exp_support": [0, 2, 0, 0, 0, 0, 1, 0],
        "i2i_co_weight": [0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 2.0],
        "i2i_co_count": [0, 0, 2, 0, 0, 0, 0, 1],
        "item_popularity": [10, 50, 20, 5, 30, 15, 25, 40],
        "anchor_popularity": [20, 20, 20, 20, 10, 10, 10, 10],
        "item_views_all": [100, 500, 200, 50, 300, 150, 250, 400],
        "item_views_24h": [10, 100, 20, 5, 60, 15, 50, 40],
        "item_favs_all": [5, 60, 10, 1, 15, 8, 20, 30],
        "item_msgs_all": [1, 10, 2, 0, 5, 2, 4, 6],
        "item_age_first_h": [24.0, 48.0, 12.0, 72.0, 24.0, 48.0, 12.0, 72.0],
        "anchor_views_all": [200, 200, 200, 200, 100, 100, 100, 100],
        "anchor_favs_all": [20, 20, 20, 20, 10, 10, 10, 10],
        "anchor_msgs_all": [2, 2, 2, 2, 1, 1, 1, 1],
        "loc_match": [1, 1, 0, 1, 1, 0, 1, 1],
        # Дополнительные источники (short24 граф/источник/extra-ranking) должны
        # учитываться в n_sources / n_strong_sources / rr_max / rr_sum.
        "in_shortsrc": [1, 0, 0, 0, 0, 0, 0, 0],
        "shortsrc_rr": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "in_arch": [0, 0, 0, 1, 0, 0, 0, 0],
        "arch_rr": [0.0, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0],
        "in_exp24": [0, 1, 0, 0, 0, 0, 0, 0],
        "rank_exp24": [100000, 5, 100000, 100000, 100000, 100000, 100000, 100000],
        "in_i2i24": [0, 0, 0, 0, 1, 0, 0, 0],
        "rank_i2i24": [100000, 100000, 100000, 100000, 7, 100000, 100000, 100000],
    }
    return pl.DataFrame(cols), list(cols)


def test_add_derived_features_no_nulls_and_no_raw_ids():
    pool, base_cols = _synthetic_pool()
    out, new_names = _add_derived_features(pool, base_cols, "v3")
    assert new_names
    assert len(new_names) == len(set(new_names))
    assert "request_id" not in new_names
    assert not any(n in ("item_id", "user_id", "anchor_item_id") for n in new_names)
    # Дубликат in_hist_x_loc удалён: остаётся только hist_x_loc.
    assert "in_hist_x_loc" not in new_names
    assert "hist_x_loc" in new_names
    for name in new_names:
        assert out[name].null_count() == 0
        assert out[name].is_finite().all()
    # В строке 0 только in_hist + in_shortsrc (in_exp/in_i2i равны 0):
    # n_strong_sources = 1 (только in_hist), n_sources = 2 c учётом shortsrc.
    assert out["n_strong_sources"].to_list()[0] == 1.0
    assert out["n_sources"].to_list()[0] == 2.0
    # В строке 1 in_exp + in_exp24 дают два сильных источника.
    assert out["n_strong_sources"].to_list()[1] == 2.0
    assert max(out["n_sources"].to_list()) == 2.0
    # rr_max/rr_sum должны учитывать shortsrc_rr и rank_exp24/rank_i2i24,
    # а новый независимый источник (in_arch/arch_rr) — динамически.
    assert out["rr_max"].to_list()[1] >= 1.0 / (1.0 + 5.0)
    assert out["n_sources"].to_list()[3] == 2.0
    assert out["rr_max"].to_list()[3] >= 0.699


def test_add_derived_features_v5_liveness_derived():
    pool, base_cols = _synthetic_pool()
    n = pool.height
    liveness = {
        "item_views_3h": [1.0, 2.0, 0.0, 5.0] * 2,
        "item_views_6h": [2.0, 2.0, 1.0, 6.0] * 2,
        "item_views_24h": [10.0, 100.0, 20.0, 5.0] * 2,
        "item_views_168h": [40.0, 300.0, 80.0, 20.0] * 2,
        "item_views_all": [100.0, 500.0, 200.0, 50.0] * 2,
        "item_msgs_3h": [0.0, 1.0, 0.0, 2.0] * 2,
        "item_msgs_24h": [1.0, 10.0, 2.0, 0.0] * 2,
        "item_msgs_all": [1.0, 10.0, 2.0, 0.0] * 2,
        "item_views_unique_24h": [8.0, 70.0, 15.0, 4.0] * 2,
        "item_views_unique_168h": [30.0, 200.0, 60.0, 15.0] * 2,
        "item_msgs_unique_24h": [1.0, 9.0, 2.0, 0.0] * 2,
        "item_views_per_user_24h": [1.25, 1.43, 1.33, 1.25] * 2,
        "item_msgs_per_user_all": [0.10, 0.20, 0.10, 0.0] * 2,
        "item_msgs_age_last_h": [72.0, 5.0, 20.0, 9999.0] * 2,
        "item_age_last_h": [10.0, 2.0, 5.0, 30.0] * 2,
        "anchor_age_last_h": [20.0, 20.0, 20.0, 20.0] * 2,
        "anchor_views_per_user_24h": [1.5, 1.5, 1.5, 1.5] * 2,
        "anchor_msgs_age_last_h": [10.0, 10.0, 10.0, 10.0] * 2,
        "item_views_accel_3_24": [0.1, 0.02, 0.0, 1.0] * 2,
        "item_views_accel_24_168": [0.25, 0.33, 0.25, 0.25] * 2,
    }
    assert all(len(v) == n for v in liveness.values())
    pool = pool.with_columns([pl.Series(k, v, dtype=pl.Float64) for k, v in liveness.items()])
    out, new_names = _add_derived_features(pool, base_cols, "v5")
    assert "item_msgs_3h_per_view_3h" in new_names
    assert "item_msgs_age_last_rank_pct_q" in new_names
    assert "item_return_views_24h" in new_names
    for name in new_names:
        assert out[name].null_count() == 0
        assert out[name].is_finite().all()
    # item_return_views_24h = views - unique, clipped >= 0.
    assert out["item_return_views_24h"].to_list()[0] == 2.0
