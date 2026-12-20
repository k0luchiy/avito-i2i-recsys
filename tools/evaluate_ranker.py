#!/usr/bin/env python3
"""OOF-оценка LightGBM/CatBoost-ранкера или ансамбля на пуле кандидатов union_priority.

Пример:
    uv run python tools/evaluate_ranker.py configs/E-20261216-gbdt-ranker/config.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from avito_i2i.candidates import (  # noqa: E402
    build_history_expansion_table,
    build_user_history_table,
    merge_priority_rankings,
    select_top_by_i2i,
    table_to_rankings,
    user_history_table_to_candidates,
)
from avito_i2i.core.config import load_config  # noqa: E402
from avito_i2i.core.paths import data_file, run_dir, work_dir  # noqa: E402
from avito_i2i.data.loaders import load_catalog, load_first_message_pairs, load_requests  # noqa: E402
from avito_i2i.features.group_affinity import (  # noqa: E402
    CATALOG_GROUP_FEATURES,
    LOCATION_AFFINITY_FEATURES,
    build_catalog_group_stats,
    build_user_location_affinity,
)
from avito_i2i.features.user_activity import (  # noqa: E402
    USER_ACTIVITY_FEATURES,
    build_user_activity_features,
)
from avito_i2i.ranking import (  # noqa: E402
    messaged_to_dict,
    select_top_by_group_popularity,
)
from avito_i2i.snapshots import (  # noqa: E402
    SEQ_FEATURES,
    build_i2i_graph,
    build_i2i_graph_weighted,
    build_time_aware_pair_features,
)
from avito_i2i.snapshots.popularity import build_item_activity_stats  # noqa: E402
from avito_i2i.tracking.frontmatter import replace_results_block, update_frontmatter  # noqa: E402
from avito_i2i.validation import (  # noqa: E402
    build_historical_split,
    evaluate_queries,
    paired_bootstrap_ci,
)
from avito_i2i.validation.metrics import per_query_scores  # noqa: E402
from avito_i2i.validation.splits import US_PER_HOUR  # noqa: E402
from evaluate import _SourceBuilders, _check_constraints  # noqa: E402
from hypotheses import update_hypotheses_file  # noqa: E402

RANK_SENTINEL = 100_000.0
AGE_SENTINEL = 99_999.0


def _find_source(sources: list[dict], kind: str) -> dict:
    for src in sources:
        if src.get("kind") == kind:
            return src
    raise ValueError(f"В candidates.sources нет источника kind={kind!r}")


def _rankings_rank_frame(rankings: dict[str, list[int]], col: str) -> pl.DataFrame:
    req_ids: list[str] = []
    items: list[int] = []
    ranks: list[int] = []
    for rid, lst in rankings.items():
        for r, item in enumerate(lst, start=1):
            req_ids.append(rid)
            items.append(int(item))
            ranks.append(r)
    return pl.DataFrame(
        {
            "request_id": req_ids,
            "item_id": pl.Series(items, dtype=pl.Int32),
            col: pl.Series(ranks, dtype=pl.Int32),
        }
    )


def _extra_ranking_cfgs(cand_cfg: dict) -> list[dict]:
    """Нормализовать extra_ranking: один dict или список независимых источников."""
    if not isinstance(cand_cfg, dict):
        return []
    raw = cand_cfg.get("extra_rankings")
    if raw is None:
        raw = cand_cfg.get("extra_ranking")
    if isinstance(raw, dict):
        return [dict(raw)]
    if isinstance(raw, (list, tuple)):
        return [dict(x) for x in raw if isinstance(x, dict)]
    return []


_EXTRA_RANK_OPTIONAL_ARRAYS = {
    "scores": "score",
    "support": "support",
    "max_cnt": "max_cnt",
    "co_weight": "co_weight",
}


def _load_extra_ranking(
    cfg: dict,
    positive_requests: pl.DataFrame,
) -> tuple[dict[str, list[int]], pl.DataFrame]:
    """Загрузить внешний top-K список кандидатов (npz: request_ids, items).

    Поддерживает опциональные 2D-массивы `scores`, `support`, `max_cnt`,
    `co_weight` (выровнены с `items`); они превращаются в колонки
    `{prefix}_{suffix}` и далее попадают в признаки ранкера.
    """
    path = Path(str(cfg["path"])).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    top_k = int(cfg.get("top_k", 50))
    prefix = str(cfg.get("feature_prefix", "svd"))
    rank_col = f"{prefix}_rank"
    z = np.load(path, allow_pickle=True)
    request_ids = [str(x) for x in z["request_ids"]]
    items = z["items"]
    optional_arrays: dict[str, tuple[str, np.ndarray]] = {}
    for key, suffix in _EXTRA_RANK_OPTIONAL_ARRAYS.items():
        if key in z.files:
            arr = np.asarray(z[key])
            if arr.ndim == 2 and arr.shape[0] == items.shape[0]:
                optional_arrays[suffix] = (key, arr)
    requested = set(str(x) for x in positive_requests["request_id"].to_list())
    rankings: dict[str, list[int]] = {}
    rid_flat: list[str] = []
    item_flat: list[int] = []
    rank_flat: list[int] = []
    opt_flat: dict[str, list[float]] = {suffix: [] for suffix in optional_arrays}
    for ri, rid in enumerate(request_ids):
        if rid not in requested:
            continue
        row = items[ri]
        picked: list[int] = []
        seen: set[int] = set()
        for j in range(min(top_k, len(row))):
            it = int(row[j])
            if it == -1:
                break
            if it in seen:
                continue
            seen.add(it)
            picked.append(it)
            rid_flat.append(rid)
            item_flat.append(it)
            rank_flat.append(len(picked))
            for suffix, (_key, arr) in optional_arrays.items():
                val = arr[ri, j] if j < arr.shape[1] else 0.0
                if val is None or not np.isfinite(float(val)):
                    val = 0.0
                opt_flat[suffix].append(float(val))
        rankings[rid] = picked
    feat_data: dict[str, object] = {
        "request_id": rid_flat,
        "item_id": pl.Series(item_flat, dtype=pl.Int32),
        rank_col: pl.Series(rank_flat, dtype=pl.Int16),
    }
    for suffix, vals in opt_flat.items():
        feat_data[f"{prefix}_{suffix}"] = pl.Series(vals, dtype=pl.Float32)
    feat = pl.DataFrame(feat_data)
    return rankings, feat


def _merge_extra_rankings(
    base_rankings: dict[str, list[int]],
    extra_rankings: dict[str, list[int]],
) -> dict[str, list[int]]:
    """Дописать кандидатов внешнего источника после базового priority-пула."""
    merged: dict[str, list[int]] = {}
    for rid, base_items in base_rankings.items():
        seen = set(int(x) for x in base_items)
        out = [int(x) for x in base_items]
        for item in extra_rankings.get(rid, ()):
            it = int(item)
            if it in seen:
                continue
            seen.add(it)
            out.append(it)
        merged[rid] = out
    return merged


def _load_extra_rank_feature(
    cfg: dict,
    positive_requests: pl.DataFrame,
) -> pl.DataFrame:
    """Таблица (qidx, item_id, svd_rank300) для join по request_id."""
    path = Path(str(cfg["path"])).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    top_k = int(cfg.get("top_k", 300))
    z = np.load(path, allow_pickle=True)
    request_ids = [str(x) for x in z["request_ids"]]
    items = z["items"][:, :top_k]
    rid_to_row = {rid: i for i, rid in enumerate(request_ids)}
    pos_ids = [str(x) for x in positive_requests["request_id"].to_list()]
    n_req, k = items.shape
    qidx_parts: list[np.ndarray] = []
    item_parts: list[np.ndarray] = []
    rank_parts: list[np.ndarray] = []
    for qidx, rid in enumerate(pos_ids):
        src_row = rid_to_row.get(rid)
        if src_row is None:
            continue
        row = np.asarray(items[src_row], dtype=np.int64)
        keep = row != -1
        if not keep.any():
            continue
        ranks = np.flatnonzero(keep).astype(np.int16) + 1
        qidx_parts.append(np.full(ranks.size, qidx, dtype=np.int32))
        item_parts.append(row[keep].astype(np.int32))
        rank_parts.append(ranks)
    if not qidx_parts:
        return pl.DataFrame(
            schema={
                "qidx": pl.Int32,
                "item_id": pl.Int32,
                "svd_rank300": pl.Int16,
            }
        )
    return pl.DataFrame(
        {
            "qidx": np.concatenate(qidx_parts),
            "item_id": np.concatenate(item_parts),
            "svd_rank300": np.concatenate(rank_parts),
        }
    )


def _add_derived_features(
    pool: pl.DataFrame,
    feature_cols: list[str],
    version: str,
) -> tuple[pl.DataFrame, list[str]]:
    """Добавить производные within-query и нормализованные признаки из кэша.

    Все признаки вычисляются из уже существующих признаков кандидатов и пула
    (без обращения к будущим событиям и без сырых ID): нормализованные ранги,
    согласие источников, популярность/граф относительно anchor и кандидатов
    запроса, доли просмотров/избранного/сообщений.
    """
    if version not in ("v3", "v4", "v5"):
        raise ValueError(f"Неизвестная версия derived_features: {version!r}")
    required = {
        "request_id",
        "in_hist",
        "in_exp",
        "in_i2i",
        "in_loc",
        "in_grp",
        "rank_hist",
        "rank_exp",
        "rank_i2i",
        "rank_loc",
        "rank_grp",
        "hist_score",
        "hist_n_events",
        "hist_pool_size",
        "exp_score",
        "exp_support",
        "i2i_co_weight",
        "i2i_co_count",
        "item_popularity",
        "anchor_popularity",
        "item_views_all",
        "item_views_24h",
        "item_favs_all",
        "item_msgs_all",
        "item_age_first_h",
        "anchor_views_all",
        "anchor_favs_all",
        "anchor_msgs_all",
        "loc_match",
    }
    missing = sorted(required.difference(pool.columns))
    if missing:
        raise ValueError(f"derived_features=v3 требует колонки: {missing}")

    def _capped_rank(col: str) -> pl.Expr:
        return (
            pl.when(pl.col(col) < 100_000)
            .then(pl.col(col).cast(pl.Float64))
            .otherwise(101.0)
            .clip(1.0, 101.0)
        )

    h = _capped_rank("rank_hist")
    ex = _capped_rank("rank_exp")
    i2 = _capped_rank("rank_i2i")
    lo = _capped_rank("rank_loc")
    gr = _capped_rank("rank_grp")
    # Учитываем дополнительные источники/признаки, если они есть в пуле:
    # short graph (exp24/i2i24), extra_ranking префиксы (rpop/convpop/shortsrc/svd),
    # SVD top-300. Иначе формулы source-agreement игнорируют новые источники.
    base_flag_cols = ["in_hist", "in_exp", "in_i2i", "in_loc", "in_grp"]
    strong_flag_cols = ["in_hist", "in_exp", "in_i2i"]
    rr_terms: list[pl.Expr] = [
        1.0 / (1.0 + h),
        1.0 / (1.0 + ex),
        1.0 / (1.0 + i2),
        1.0 / (1.0 + lo),
        1.0 / (1.0 + gr),
    ]
    handled_flags = set(base_flag_cols) | {"in_svd300", "in_exp24", "in_i2i24"}
    for flag_col in sorted(pool.columns):
        if not flag_col.startswith("in_") or flag_col in handled_flags:
            continue
        prefix = flag_col[len("in_") :]
        rr_col = f"{prefix}_rr"
        if rr_col in pool.columns:
            base_flag_cols.append(flag_col)
            rr_terms.append(pl.col(rr_col).cast(pl.Float64))
            handled_flags.add(flag_col)
    if "in_svd300" in pool.columns and "svd_rr300" in pool.columns:
        base_flag_cols.append("in_svd300")
        rr_terms.append(pl.col("svd_rr300").cast(pl.Float64))
    for name in ("exp24", "i2i24"):
        flag_col = f"in_{name}"
        rank_col = f"rank_{name}"
        if flag_col in pool.columns and rank_col in pool.columns:
            base_flag_cols.append(flag_col)
            strong_flag_cols.append(flag_col)
            rr_terms.append(1.0 / (1.0 + _capped_rank(rank_col)))

    def _sum_exprs(exprs_list: list[pl.Expr]) -> pl.Expr:
        total = exprs_list[0]
        for expr in exprs_list[1:]:
            total = total + expr
        return total

    pop = pl.col("item_popularity").cast(pl.Float64)
    apop = pl.col("anchor_popularity").cast(pl.Float64)
    views = pl.col("item_views_all").cast(pl.Float64)
    views24 = pl.col("item_views_24h").cast(pl.Float64)
    favs = pl.col("item_favs_all").cast(pl.Float64)
    msgs = pl.col("item_msgs_all").cast(pl.Float64)
    aviews = pl.col("anchor_views_all").cast(pl.Float64)
    afavs = pl.col("anchor_favs_all").cast(pl.Float64)
    amsgs = pl.col("anchor_msgs_all").cast(pl.Float64)
    age_first = pl.col("item_age_first_h").cast(pl.Float64)
    exp_score = pl.col("exp_score").cast(pl.Float64)
    hist_score = pl.col("hist_score").cast(pl.Float64)
    i2i_w = pl.col("i2i_co_weight").cast(pl.Float64)
    i2i_c = pl.col("i2i_co_count").cast(pl.Float64)

    item_msg_rate = (msgs + 0.5) / (views + 10.0)
    anchor_msg_rate = (amsgs + 0.5) / (aviews + 10.0)
    item_fav_rate = (favs + 0.5) / (views + 10.0)
    anchor_fav_rate = (afavs + 0.5) / (aviews + 10.0)
    exp_score_per_hist = exp_score / (pl.col("hist_pool_size").cast(pl.Float64) + 1.0)

    exprs: dict[str, pl.Expr] = {
        "n_sources": _sum_exprs(
            [pl.col(c).cast(pl.Float64) for c in base_flag_cols]
        ),
        "n_strong_sources": _sum_exprs(
            [pl.col(c).cast(pl.Float64) for c in strong_flag_cols]
        ),
        "n_hist_i2i_exp": (
            pl.col("in_hist") * pl.col("in_i2i") * pl.col("in_exp")
        ).cast(pl.Float64),
        "hist_rank_pct": pl.min_horizontal(
            h / (pl.col("hist_pool_size").cast(pl.Float64) + 1.0), pl.lit(1.0)
        ),
        "rank_hist_capped": h,
        "rank_exp_capped": ex,
        "rank_i2i_capped": i2,
        "rr_hist": 1.0 / (1.0 + h),
        "rr_exp": 1.0 / (1.0 + ex),
        "rr_i2i": 1.0 / (1.0 + i2),
        "rr_loc": 1.0 / (1.0 + lo),
        "rr_grp": 1.0 / (1.0 + gr),
        "rr_max": pl.max_horizontal(*rr_terms),
        "rr_sum": _sum_exprs(rr_terms),
        "log_pop": (pop + 1.0).log(),
        "pop_vs_anchor": (pop + 1.0).log() - (apop + 1.0).log(),
        "i2i_norm_pop": i2i_w / ((pop + 1.0).sqrt() * (apop + 1.0).sqrt() + 1e-6),
        "i2i_norm_item_pop": i2i_w / (pop + 1.0),
        "i2i_weight_per_count": (i2i_w + 1e-6) / (i2i_c + 1.0),
        "exp_per_hist_pop": exp_score_per_hist / (pop + 1.0),
        "exp_per_support_pop": exp_score / (
            (pl.col("exp_support").cast(pl.Float64) + 1.0) * (pop + 1.0)
        ),
        "hist_score_per_event": hist_score / (
            pl.col("hist_n_events").cast(pl.Float64) + 1.0
        ),
        "item_msg_rate": item_msg_rate,
        "item_fav_rate": item_fav_rate,
        "anchor_msg_rate": anchor_msg_rate,
        "anchor_fav_rate": anchor_fav_rate,
        "msg_rate_vs_anchor": item_msg_rate - anchor_msg_rate,
        "fav_rate_vs_anchor": item_fav_rate - anchor_fav_rate,
        "views_per_hour": views / (age_first.clip(1.0, 672.0)),
        "views24_ratio_smooth": (views24 + 1.0) / (views + 2.0),
        "item_msg_per_view_anchor": (msgs + 1.0) / (aviews + 10.0),
        "i2i_x_exp": (
            pl.col("in_i2i") * pl.col("in_exp")
        ).cast(pl.Float64),
        "hist_x_loc": (
            pl.col("in_hist") * pl.col("loc_match")
        ).cast(pl.Float64),
        "q_item_pop_mean": pop.mean().over("request_id"),
        "q_item_pop_std": pop.std().fill_null(0.0).over("request_id"),
        "q_item_pop_rank_pct": (
            pop.rank("average", descending=True).over("request_id")
            / pl.len().over("request_id").cast(pl.Float64)
        ),
        "item_pop_z_q": (pop - pop.mean().over("request_id"))
        / (pop.std().fill_null(0.0).over("request_id") + 1e-6),
        "hist_score_rank_pct_q": (
            hist_score.rank("average", descending=True).over("request_id")
            / pl.len().over("request_id").cast(pl.Float64)
        ),
        "exp_score_rank_pct_q": (
            exp_score.rank("average", descending=True).over("request_id")
            / pl.len().over("request_id").cast(pl.Float64)
        ),
        "i2i_weight_rank_pct_q": (
            i2i_w.rank("average", descending=True).over("request_id")
            / pl.len().over("request_id").cast(pl.Float64)
        ),
        "hist_score_diff_qmean": hist_score - hist_score.mean().over("request_id"),
        "exp_score_diff_qmean": exp_score - exp_score.mean().over("request_id"),
        "i2i_weight_diff_qmean": i2i_w - i2i_w.mean().over("request_id"),
        "q_hist_candidates": pl.col("in_hist").sum().cast(pl.Float64).over("request_id"),
        "q_exp_candidates": pl.col("in_exp").sum().cast(pl.Float64).over("request_id"),
        "q_i2i_candidates": pl.col("in_i2i").sum().cast(pl.Float64).over("request_id"),
    }
    if version == "v4":
        need_svd = {
            "in_svd",
            "svd_rank_capped",
            "svd_rr",
            "in_svd300",
            "svd_rank300_capped",
            "svd_rr300",
        }
        missing_svd = sorted(need_svd.difference(pool.columns))
        if missing_svd:
            raise ValueError(f"derived_features=v4 требует SVD-колонки: {missing_svd}")
        exprs.update(
            {
                "rr_max_all": pl.max_horizontal(exprs["rr_max"], pl.col("svd_rr300")),
                "rr_sum_all": exprs["rr_sum"] + pl.col("svd_rr300"),
                "n_sources_plus_svd300": (
                    exprs["n_sources"] + pl.col("in_svd300").cast(pl.Float64)
                ),
                "n_strong_plus_svd300": (
                    exprs["n_strong_sources"] + pl.col("in_svd300").cast(pl.Float64)
                ),
                "svd_only300": (
                    pl.col("in_svd300").cast(pl.Float64)
                    * (
                        1.0
                        - pl.max_horizontal(
                            pl.col("in_hist").cast(pl.Float64),
                            pl.col("in_exp").cast(pl.Float64),
                            pl.col("in_i2i").cast(pl.Float64),
                            pl.col("in_loc").cast(pl.Float64),
                            pl.col("in_grp").cast(pl.Float64),
                        )
                    )
                ),
                "rank_best_all": pl.min_horizontal(
                    h, ex, i2, lo, gr, pl.col("svd_rank300_capped")
                ),
                "svd_rank_gap_best": (
                    pl.col("svd_rank300_capped")
                    - pl.min_horizontal(h, ex, i2, lo, gr)
                ),
                "q_svd300_candidates": (
                    pl.col("in_svd300").sum().cast(pl.Float64).over("request_id")
                ),
            }
        )
    if version == "v5":
        need_live = {
            "item_views_3h",
            "item_views_6h",
            "item_views_24h",
            "item_views_168h",
            "item_views_all",
            "item_msgs_3h",
            "item_msgs_24h",
            "item_msgs_all",
            "item_views_unique_24h",
            "item_views_unique_168h",
            "item_msgs_unique_24h",
            "item_views_per_user_24h",
            "item_msgs_per_user_all",
            "item_msgs_age_last_h",
            "item_age_last_h",
            "anchor_age_last_h",
            "anchor_views_per_user_24h",
            "anchor_msgs_age_last_h",
            "item_views_accel_3_24",
            "item_views_accel_24_168",
        }
        missing_live = sorted(need_live.difference(pool.columns))
        if missing_live:
            raise ValueError(f"derived_features=v5 требует колонки: {missing_live}")
        iv3 = pl.col("item_views_3h").cast(pl.Float64).fill_null(0.0)
        iv6 = pl.col("item_views_6h").cast(pl.Float64).fill_null(0.0)
        iv24 = pl.col("item_views_24h").cast(pl.Float64).fill_null(0.0)
        iv168 = pl.col("item_views_168h").cast(pl.Float64).fill_null(0.0)
        im3 = pl.col("item_msgs_3h").cast(pl.Float64).fill_null(0.0)
        im24 = pl.col("item_msgs_24h").cast(pl.Float64).fill_null(0.0)
        im_all = pl.col("item_msgs_all").cast(pl.Float64).fill_null(0.0)
        iu24 = pl.col("item_views_unique_24h").cast(pl.Float64).fill_null(0.0)
        iu168 = pl.col("item_views_unique_168h").cast(pl.Float64).fill_null(0.0)
        imu24 = pl.col("item_msgs_unique_24h").cast(pl.Float64).fill_null(0.0)
        ivpu24 = pl.col("item_views_per_user_24h").cast(pl.Float64).fill_null(0.0)
        impu_all = pl.col("item_msgs_per_user_all").cast(pl.Float64).fill_null(0.0)
        aim_pu24 = pl.col("anchor_views_per_user_24h").cast(pl.Float64).fill_null(0.0)
        ims_age = pl.col("item_msgs_age_last_h").cast(pl.Float64).fill_null(9999.0).clip(0.0, 9999.0)
        i_age = pl.col("item_age_last_h").cast(pl.Float64).fill_null(9999.0).clip(0.0, 9999.0)
        a_age = pl.col("anchor_age_last_h").cast(pl.Float64).fill_null(9999.0).clip(0.0, 9999.0)
        ams_age = pl.col("anchor_msgs_age_last_h").cast(pl.Float64).fill_null(9999.0).clip(0.0, 9999.0)
        accel3 = pl.col("item_views_accel_3_24").cast(pl.Float64).fill_null(0.0)
        accel24 = pl.col("item_views_accel_24_168").cast(pl.Float64).fill_null(0.0)

        def _q_rank_pct(expr: pl.Expr, *, descending: bool) -> pl.Expr:
            return (
                expr.rank("average", descending=descending).over("request_id")
                / pl.len().over("request_id").cast(pl.Float64)
            )

        exprs.update(
            {
                "item_msgs_3h_per_view_3h": (im3 + 0.2) / (iv3 + 5.0),
                "item_msgs_24h_per_view_24h": (im24 + 0.5) / (iv24 + 10.0),
                "item_views_3h_share_24h": (iv3 + 0.5) / (iv24 + 2.0),
                "item_views_6h_share_24h": (iv6 + 0.5) / (iv24 + 2.0),
                "item_views_168h_share_all": (iv168 + 1.0) / (pl.col("item_views_all").cast(pl.Float64).fill_null(0.0) + 2.0),
                "item_views_unique_ratio_24h": iu24 / (iv24 + 1.0),
                "item_views_unique_ratio_168h": iu168 / (iv168 + 1.0),
                "item_msgs_unique_ratio_24h": imu24 / (im24 + 1.0),
                "item_return_views_24h": (iv24 - iu24).clip(lower_bound=0.0),
                "item_return_views_per_user_24h": (iv24 - iu24).clip(lower_bound=0.0) / (iu24 + 1.0),
                "item_views_per_user_logratio_anchor_24h": (
                    (ivpu24 + 1.0).log() - (aim_pu24 + 1.0).log()
                ),
                "item_msgs_per_user_logratio_anchor_24h": (
                    (impu_all + 1.0).log() - (aim_pu24 + 1.0).log()
                ),
                "item_age_last_h_diff_anchor": i_age - a_age,
                "item_msgs_age_last_h_diff_anchor": ims_age - ams_age,
                "item_msgs_age_last_rank_pct_q": _q_rank_pct(ims_age, descending=False),
                "item_views_3h_rank_pct_q": _q_rank_pct(iv3, descending=True),
                "item_views_24h_rank_pct_q": _q_rank_pct(iv24, descending=True),
                "item_views_accel_3_24_diff_qmean": accel3 - accel3.mean().over("request_id"),
                "item_views_accel_24_168_diff_qmean": accel24 - accel24.mean().over("request_id"),
                "item_msgs_age_last_diff_qmean": ims_age - ims_age.mean().over("request_id"),
                "item_live_rank_pct_q": _q_rank_pct(
                    (im3 + 0.2) / (iv3 + 5.0) * (iv3 + 1.0).log1p(), descending=True
                ),
            }
        )
    new_names = [name for name in exprs if name not in feature_cols]
    pool = pool.with_columns(
        [
            exprs[name].cast(pl.Float32).fill_null(0.0).fill_nan(0.0).alias(name)
            for name in new_names
        ]
    )
    return pool, new_names


def _rankings_from_scores(
    pool: pl.DataFrame,
    positive_requests: pl.DataFrame,
    scores: np.ndarray,
) -> dict[str, list[int]]:
    """Собрать ранжирование по массиву скоров (tie-break по item_id, как в оценке)."""
    tmp = pool.select(["qidx", "item_id"]).with_columns(
        pl.Series("_score", np.asarray(scores, dtype=np.float32))
    )
    ranked = tmp.sort(["qidx", "_score", "item_id"], descending=[False, True, False])
    rid_map = positive_requests.select(["request_id"]).with_row_index("qidx")
    ranked_groups = ranked.group_by("qidx", maintain_order=True).agg(
        pl.col("item_id").implode().alias("items")
    ).join(
        rid_map.with_columns(pl.col("qidx").cast(pl.Int32)),
        on="qidx",
        how="left",
    )
    return {
        str(row["request_id"]): [int(x) for x in row["items"]]
        for row in ranked_groups.iter_rows(named=True)
    }


def _results_block(results: dict) -> str:
    m = results["metrics"]
    comp = results["comparison"]
    nd = comp["ndcg"]
    rc = comp["recall"]
    lines = [
        f"_Обновлено автоматически: {results['updated_at']}; артефакты: `artifacts/runs/{results['experiment_id']}`_",
        "",
        f"Ранкер: `{results['ranker']['kind']}`, {results['ranker']['n_folds']}-fold GroupKFold по `user_id`, "
        f"признаков: {len(results['features'])}, пул: `{results['pool_source']}`.",
        "",
        "| Метрика | Значение |",
        "|---|---:|",
        f"| запросов в окне валидации | {results['split']['n_requests']} |",
        f"| запросов с непустым R_q | {results['split']['n_positive_requests']} |",
        f"| строк в пуле кандидатов | {results['dataset_rows']} |",
        f"| **NDCG@10 OOF (mean_positive)** | **{m['ndcg_at_10_mean_positive']:.6f}** |",
        f"| NDCG@10 (mean_all) | {m['ndcg_at_10_mean_all']:.6f} |",
        f"| **Recall@100 (mean_positive)** | **{m['recall_at_100_mean_positive']:.6f}** |",
        f"| hit@10 | {m['hit_at_10_positive']:.4f} |",
        f"| нарушений ограничений | {results['constraints']['violations']} |",
        f"| время выполнения, с | {results['elapsed_s']:.1f} |",
        "",
        f"Сравнение OOF с `{comp['baseline_id']}` (парный бутстреп, n={nd['n']}):",
        "",
        "| Метрика | Δ (наша − baseline) | 95% CI | p(Δ≤0) |",
        "|---|---:|---|---:|",
        f"| NDCG@10 | {nd['mean_diff']:+.6f} | [{nd['ci_low']:+.6f}, {nd['ci_high']:+.6f}] | {nd['p_le_0']:.4f} |",
        f"| Recall@100 | {rc['mean_diff']:+.6f} | [{rc['ci_low']:+.6f}, {rc['ci_high']:+.6f}] | {rc['p_le_0']:.4f} |",
    ]
    if results.get("model_metrics"):
        lines += ["", "OOF NDCG@10 по отдельным моделям:", ""]
        for name, mm in results["model_metrics"].items():
            lines.append(
                f"- `{name}`: {mm['ndcg_at_10_mean_positive']:.6f} "
                f"(Recall@100 {mm['recall_at_100_mean_positive']:.6f})"
            )
    if results.get("feature_importance"):
        lines += ["", "Топ признаков по gain:", ""]
        for name, gain in results["feature_importance"][:12]:
            lines.append(f"- `{name}`: {gain:.1f}")
    return "\n".join(lines)


def _model_feature_gains(model: object, n_features: int) -> np.ndarray | None:
    """Достать gain-важности из LightGBM/CatBoost модели (или None)."""
    gains = None
    if hasattr(model, "feature_importance"):
        try:
            gains = model.feature_importance(importance_type="gain")
        except TypeError:
            gains = None
    if gains is None and hasattr(model, "get_feature_importance"):
        try:
            gains = model.get_feature_importance(type="FeatureImportance")
        except Exception:  # noqa: BLE001 - CatBoost может требовать train Pool
            gains = None
    if gains is None:
        return None
    arr = np.asarray(gains, dtype=np.float64).reshape(-1)
    return arr if arr.size == n_features else None


def _file_sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _src_tree_sha256() -> str:
    """Хэш всех python-файлов src/avito_i2i (влияют на сборку признаков)."""
    h = hashlib.sha256()
    src_dir = ROOT / "src" / "avito_i2i"
    for path in sorted(src_dir.rglob("*.py")):
        h.update(str(path.relative_to(ROOT)).encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _data_file_meta(data_cfg: dict) -> dict[str, dict[str, int]]:
    """Размер и mtime (ns) входных parquet-файлов для инвалидации кэша."""
    out: dict[str, dict[str, int]] = {}
    for key in ("catalog_filename", "history_filename"):
        name = data_cfg.get(key)
        if not name:
            continue
        try:
            p = data_file(str(name))
        except Exception:  # noqa: BLE001
            p = ROOT / "data" / str(name)
        if p.exists():
            st = p.stat()
            out[str(name)] = {
                "size": int(st.st_size),
                "mtime_ns": int(st.st_mtime_ns),
            }
    return out


def _cache_signature(
    cand_cfg: dict,
    ranker_cfg: dict,
    cutoff_hours: float,
    val_cfg: dict,
    data_cfg: dict,
) -> str:
    """Детерминированный отпечаток конфига, кода и данных для dataset_cache."""
    payload = {
        "cutoff_hours": float(cutoff_hours),
        "validation": val_cfg,
        "data": data_cfg,
        "candidates": cand_cfg,
        "ranker": {
            k: ranker_cfg.get(k)
            for k in (
                "feature_set",
                "derived_features",
                "extra_rank_feature",
                "extra_seq_graph",
                "activity_features",
                "short_activity_windows",
                "user_activity_features",
                "liveness_features",
                "group_affinity_features",
            )
        },
        "src_sha256": _src_tree_sha256(),
        "data_files": _data_file_meta(data_cfg),
    }
    for extra_cfg in _extra_ranking_cfgs(cand_cfg):
        if extra_cfg.get("path"):
            p = Path(str(extra_cfg["path"])).expanduser()
            if not p.is_absolute():
                p = ROOT / p
            payload.setdefault("files", {})[str(extra_cfg["path"])] = _file_sha256(p)
    extra_cfg = ranker_cfg.get("extra_rank_feature")
    if isinstance(extra_cfg, dict) and extra_cfg.get("path"):
        p = Path(str(extra_cfg["path"])).expanduser()
        if not p.is_absolute():
            p = ROOT / p
        payload.setdefault("files", {})[str(extra_cfg["path"])] = _file_sha256(p)
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class _InferenceSplit:
    """Минимальная заглушка split для инференса на внешних запросах."""

    def __init__(self, positive_requests: pl.DataFrame):
        self.requests = positive_requests
        self.targets = pl.DataFrame(
            schema={"request_id": pl.Utf8, "target_item_id": pl.Int32}
        )
        self.n_requests = int(positive_requests.height)
        self.n_positive_requests = int(positive_requests.height)
        self.n_targets = 0


def _score_test_pool_and_write(
    pool: pl.DataFrame,
    feature_cols: list[str],
    positive_requests: pl.DataFrame,
    catalog: pl.DataFrame,
    messaged_by_user: dict[int, set[int]],
    models_dir: Path,
    ranker_cfg: dict,
    output_path: Path,
    request_ids_order: list[str],
    *,
    top_out: int = 10,
) -> dict:
    """Загрузить сохранённые финальные модели, смешать z-score и записать top-N."""
    import csv

    manifest_path = models_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        names = list(manifest["model_names"])
        libs = list(manifest["model_libraries"])
        objs = list(manifest["model_objectives"])
        weights = [float(w) for w in manifest["blend_weights"]]
        if list(manifest["feature_cols"]) != list(feature_cols):
            raise SystemExit("feature_cols в manifest.json не совпадают с кэшем")
    else:
        specs = (
            [dict(ranker_cfg, name=ranker_cfg.get("name", "lightgbm_lambdarank"))]
            if str(ranker_cfg.get("kind")) == "lightgbm_lambdarank"
            else list(ranker_cfg.get("models", []))
        )
        names = [str(s.get("name", s.get("objective", "model"))) for s in specs]
        libs = [str(s.get("library", ranker_cfg.get("library", "lightgbm"))).lower() for s in specs]
        objs = [str(s.get("objective", ranker_cfg.get("objective", "lambdarank"))) for s in specs]
        weights = ranker_cfg.get("blend", {}).get("weights")
        if not weights or len(weights) != len(specs):
            weights = [1.0] * len(specs)
        weights = [float(w) for w in weights]

    X = pool.select(feature_cols).to_numpy().astype(np.float32)
    qidx = pool["qidx"].to_numpy().astype(np.int64)
    counts = np.bincount(qidx)
    z_sum = np.zeros(len(pool), dtype=np.float64)
    pred_by_model = {}
    for name, lib, obj, weight in zip(names, libs, objs, weights):
        if lib == "catboost":
            from catboost import CatBoostClassifier, CatBoostRanker

            if obj == "binary":
                model = CatBoostClassifier()
                model.load_model(str(models_dir / f"{name}.cbm"))
                pred = model.predict_proba(X)[:, 1]
            else:
                model = CatBoostRanker()
                model.load_model(str(models_dir / f"{name}.cbm"))
                pred = model.predict(X)
        else:
            booster = lgb.Booster(model_file=str(models_dir / f"{name}.txt"))
            pred = booster.predict(X)
        sc = np.asarray(pred, dtype=np.float64).reshape(-1)
        pred_by_model[name] = sc
        mean = np.bincount(qidx, weights=sc) / np.maximum(counts, 1)
        var = (
            np.bincount(qidx, weights=sc * sc) / np.maximum(counts, 1)
            - mean * mean
        )
        std = np.sqrt(np.maximum(var, 1e-12))
        z_sum += float(weight) * (sc - mean[qidx]) / std[qidx]
    blend = (z_sum / max(sum(weights), 1e-12)).astype(np.float32)
    score_df = pl.DataFrame(
        {
            "request_id": pool["request_id"],
            "qidx": pool["qidx"],
            "item_id": pool["item_id"],
            "score": blend,
        }
    )
    ranked = (
        score_df.sort(["qidx", "score", "item_id"], descending=[False, True, False])
        .with_columns(pl.col("item_id").cum_count().over("qidx").alias("rk"))
        .filter(pl.col("rk") <= top_out)
    )
    answers: dict[str, str] = {}
    rankings: dict[str, list[int]] = {}
    for row in (
        ranked.group_by("request_id", maintain_order=True)
        .agg(pl.col("item_id").implode().alias("items"))
        .iter_rows(named=True)
    ):
        rid = str(row["request_id"])
        items = [int(x) for x in row["items"]][:top_out]
        rankings[rid] = items
        answers[rid] = " ".join(str(x) for x in items)

    constraints = _check_constraints(positive_requests, rankings, catalog, messaged_by_user)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["request_id", "item_ids"])
        for rid in request_ids_order:
            writer.writerow([rid, answers.get(str(rid), "")])
    missing = sum(1 for rid in request_ids_order if str(rid) not in answers)
    print(
        f"[infer] wrote {output_path} rows={len(request_ids_order)} missing={missing} "
        f"violations={constraints.get('violations', 0)}",
        flush=True,
    )
    return {"missing": missing, "constraints": constraints}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--set", action="append", default=None)
    parser.add_argument("--no-update", action="store_true")
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="только собрать/загрузить dataset_cache и выйти (без обучения моделей)",
    )
    parser.add_argument(
        "--infer-requests",
        default=None,
        help="режим инференса: parquet с внешними запросами (request_id,user_id,anchor_item_id,anchor_view_offset_us)",
    )
    parser.add_argument(
        "--test-cache",
        default=None,
        help="отдельный dataset_cache для инференса (чтобы не перезаписать валидационный кэш)",
    )
    parser.add_argument("--models-dir", default=None, help="папка с manifest.json и моделями")
    parser.add_argument("--output", default="answer_ranker.csv", help="выходной CSV для --infer-requests")
    parser.add_argument("--top-out", type=int, default=10)
    args = parser.parse_args(argv)

    t0 = time.time()
    cfg = load_config(args.config, overrides=args.set)
    exp = cfg.get("experiment", {})
    exp_id = exp.get("id") or Path(args.config).parent.name
    val_cfg = cfg.get("validation", {})
    data_cfg = cfg.get("data", {})
    cand_cfg = cfg["candidates"]
    ranker_cfg = cfg["ranker"]
    if cand_cfg.get("kind") != "union_priority":
        raise SystemExit("evaluate_ranker поддерживает только candidates.kind=union_priority")
    if ranker_cfg.get("kind") not in (
        "lightgbm_lambdarank",
        "lightgbm_ensemble",
        "gbdt_ensemble",
    ):
        raise SystemExit(f"Неизвестный ranker.kind: {ranker_cfg.get('kind')!r}")
    feature_set = str(ranker_cfg.get("feature_set", "v1"))
    extra_ranking_cfgs = _extra_ranking_cfgs(cand_cfg)
    extra_rank_feature_cfg = ranker_cfg.get("extra_rank_feature")
    seq_graph_cfg = ranker_cfg.get("extra_seq_graph")

    catalog_path = data_file(data_cfg["catalog_filename"])
    history_path = data_file(data_cfg["history_filename"])
    catalog = load_catalog(catalog_path)
    infer_mode = args.infer_requests is not None
    cutoff_hours = float(cand_cfg.get("cutoff_hours", -96))
    cutoff_us = int(cutoff_hours * US_PER_HOUR)
    k_ndcg = int(val_cfg.get("ndcg_k", 10))
    k_recall = int(val_cfg.get("recall_k", 100))
    top_k = int(cand_cfg.get("top_k_candidates", 100))
    request_ids_order: list[str] = []

    if infer_mode:
        req_path = Path(str(args.infer_requests)).expanduser()
        if not req_path.is_absolute():
            req_path = ROOT / req_path
            if not req_path.exists():
                req_path = data_file(str(args.infer_requests))
        request_ids_order = [
            str(x) for x in pl.read_parquet(req_path, columns=["request_id"])["request_id"].to_list()
        ]
        cutoff_hours = 0.0
        cutoff_us = 0
        positive_requests = (
            load_requests(req_path, catalog)
            .filter(
                pl.col("anchor_microcat_id").is_not_null()
                & pl.col("anchor_region_id").is_not_null()
            )
            .select(
                [
                    "request_id",
                    "user_id",
                    "anchor_item_id",
                    "anchor_view_offset_us",
                    "anchor_microcat_id",
                    "anchor_region_id",
                    "anchor_location_id",
                ]
            )
            .sort("request_id")
        )
        split = _InferenceSplit(positive_requests)
        relevant = {}
        users_list = positive_requests["user_id"].unique().sort().to_list()
        messaged = load_first_message_pairs(history_path, cutoff_us=cutoff_us)
        messaged_by_user = messaged_to_dict(messaged, users=users_list)
        print(
            f"[{exp_id}] inference requests={split.n_requests}, cutoff=T0={cutoff_hours:+.1f}ч ({time.time() - t0:.1f}с)",
            flush=True,
        )
    else:
        print(f"[{exp_id}] split T0={cutoff_hours:+.1f}ч ...", flush=True)
        split = build_historical_split(
            history_path,
            catalog,
            cutoff_us,
            request_window_hours=float(val_cfg.get("request_window_hours", 6)),
            target_horizon_hours=float(val_cfg.get("target_horizon_hours", 24)),
            target_event_type=val_cfg.get("target_event_type", "first_text_message"),
        )
        positive_requests = split.positive_requests()
        relevant = split.relevant_positive()
        users_list = positive_requests["user_id"].unique().sort().to_list()
        messaged = load_first_message_pairs(history_path, cutoff_us=cutoff_us)
        messaged_by_user = messaged_to_dict(messaged, users=users_list)
        print(
            f"  запросов={split.n_requests}, позитивных={split.n_positive_requests}, "
            f"целей={split.n_targets} ({time.time() - t0:.1f}с)",
            flush=True,
        )

    dataset_cache = ranker_cfg.get("dataset_cache")
    cache_path = None
    if infer_mode:
        if not args.test_cache:
            raise SystemExit(
                "--infer-requests требует --test-cache (нельзя молча грузить валидационный dataset_cache)"
            )
        cache_path = Path(str(args.test_cache)).expanduser()
        if not cache_path.is_absolute():
            cache_path = work_dir() / cache_path
    elif dataset_cache:
        cache_path = Path(str(dataset_cache)).expanduser()
        if not cache_path.is_absolute():
            cache_path = work_dir() / cache_path
    cache_signature = _cache_signature(cand_cfg, ranker_cfg, cutoff_hours, val_cfg, data_cfg)
    extra_feat = None
    if cache_path is not None and cache_path.exists():
        pool = pl.read_parquet(cache_path)
        meta_path = cache_path.with_suffix(cache_path.suffix + ".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        feature_cols = meta["feature_cols"]
        stored_sig = meta.get("cache_signature")
        stored_ver = int(meta.get("cache_signature_version", 1))
        if stored_sig is None:
            print(
                "  WARNING: legacy dataset_cache без cache_signature — совместимость не проверяется",
                flush=True,
            )
        elif stored_ver >= 2 and stored_sig != cache_signature:
            raise SystemExit(
                f"dataset_cache {cache_path} не соответствует конфигу/коду/данным "
                f"(signature {stored_sig[:12]} != {cache_signature[:12]}); "
                "удалите кэш или укажите новый dataset_cache"
            )
        elif stored_ver < 2:
            print(
                "  WARNING: legacy dataset_cache (cache_signature v1) — "
                "проверка версии src/ и метаданных данных не выполнялась",
                flush=True,
            )
        print(
            f"  датасет загружен из кэша: {cache_path} "
            f"({len(feature_cols)} признаков, {time.time() - t0:.1f}с)",
            flush=True,
        )
    else:
        sources = cand_cfg["sources"]
        hist_cfg = _find_source(sources, "user_history")
        exp_cfg = _find_source(sources, "history_expansion")
        i2i_cfg = _find_source(sources, "anchor_i2i")
        loc_cfg = _find_source(sources, "location_popularity")
        grp_cfg = _find_source(sources, "group_popularity")
        builders = _SourceBuilders(history_path, catalog)

        print("  строю user_history table ...", flush=True)
        hist_table = build_user_history_table(
            history_path,
            catalog,
            positive_requests,
            messaged,
            fav_weight=float(hist_cfg.get("fav_weight", 5.0)),
            recency_weight=float(hist_cfg.get("recency_weight", 3.0)),
            count_weight=float(hist_cfg.get("count_weight", 1.0)),
        )
        hist_rankings = user_history_table_to_candidates(hist_table, top_k=top_k)
        print(f"    history: {hist_table.height} строк ({time.time() - t0:.1f}с)", flush=True)

        print("  строю history_expansion table ...", flush=True)
        exp_table, exp_info = build_history_expansion_table(
            history_path,
            catalog,
            positive_requests,
            messaged,
            cutoff_us=cutoff_us,
            top_k=top_k,
            history_items_per_request=int(exp_cfg.get("history_items_per_request", 20)),
            snapshot_lag_hours=float(exp_cfg.get("snapshot_lag_hours", 6)),
            window_hours=float(exp_cfg.get("window_hours", 168)),
            max_items_per_user_group=int(exp_cfg.get("max_items_per_user_group", 10)),
            fav_boost=float(exp_cfg.get("fav_boost", 2.0)),
            chunk_size=int(exp_cfg.get("chunk_size", 4096)),
            graph_version=str(exp_cfg.get("graph_version", "v1")),
            event_weights=exp_cfg.get("event_weights"),
            graph_score_col=str(exp_cfg.get("graph_score_col", "co_count")),
            older_window_weight=float(exp_cfg.get("older_window_weight", 0.0)),
        )
        exp_rankings = table_to_rankings(exp_table, rank_col="rank_exp", item_col="item_id", top_k=top_k)
        print(
            f"    expansion: {exp_table.height} строк, {exp_info} ({time.time() - t0:.1f}с)",
            flush=True,
        )

        lag = float(i2i_cfg.get("snapshot_lag_hours", 6))
        snapshot_cutoff_us = cutoff_us - int(lag * US_PER_HOUR)
        anchor_ids = positive_requests["anchor_item_id"].unique().to_list()
        graph_version = str(i2i_cfg.get("graph_version", "v1"))
        i2i_graph_extra = bool(i2i_cfg.get("event_type_features", False))
        if graph_version == "v2":
            graph = build_i2i_graph_weighted(
                history_path,
                catalog,
                snapshot_cutoff_us,
                window_hours=float(i2i_cfg.get("window_hours", 168)),
                max_items_per_user_group=int(i2i_cfg.get("max_items_per_user_group", 10)),
                anchor_item_ids=anchor_ids,
                event_weights=i2i_cfg.get("event_weights"),
                older_window_weight=float(i2i_cfg.get("older_window_weight", 0.0)),
                event_type_features=i2i_graph_extra,
            )
        else:
            graph = builders.graph(
                snapshot_cutoff_us,
                float(i2i_cfg.get("window_hours", 168)),
                int(i2i_cfg.get("max_items_per_user_group", 10)),
                anchor_ids,
            )
        i2i_score_col = str(
            i2i_cfg.get("graph_score_col", "co_weight" if graph_version == "v2" else "co_count")
        )
        if i2i_score_col not in graph.columns:
            i2i_score_col = "co_count" if "co_count" in graph.columns else graph.columns[-1]
        i2i_rankings = select_top_by_i2i(
            positive_requests,
            graph,
            messaged_by_user,
            top_k=top_k,
            score_col=i2i_score_col,
        )
        print(f"    anchor_i2i: {graph.height} рёбер ({time.time() - t0:.1f}с)", flush=True)

        loc_lag = float(loc_cfg.get("snapshot_lag_hours", 6))
        loc_cutoff_us = cutoff_us - int(loc_lag * US_PER_HOUR)
        loc_lists, _ = builders.group_lists(
            loc_cutoff_us,
            loc_cfg.get("score_event_type", "view"),
            ["microcat_id", "region_id", "location_id"],
            int(loc_cfg.get("top_n_per_group", 1000)),
        )
        loc_rankings = select_top_by_group_popularity(
            positive_requests,
            loc_lists,
            messaged_by_user,
            top_k=top_k,
            key_cols=["anchor_microcat_id", "anchor_region_id", "anchor_location_id"],
        )
        grp_lag = float(grp_cfg.get("snapshot_lag_hours", 6))
        grp_cutoff_us = cutoff_us - int(grp_lag * US_PER_HOUR)
        grp_lists, _ = builders.group_lists(
            grp_cutoff_us,
            grp_cfg.get("score_event_type", "view"),
            ["microcat_id", "region_id"],
            int(grp_cfg.get("top_n_per_group", 1000)),
        )
        grp_rankings = select_top_by_group_popularity(
            positive_requests,
            grp_lists,
            messaged_by_user,
            top_k=top_k,
            key_cols=["anchor_microcat_id", "anchor_region_id"],
        )
        print(f"    popularity sources готовы ({time.time() - t0:.1f}с)", flush=True)

        pool_rankings = merge_priority_rankings(
            [hist_rankings, exp_rankings, i2i_rankings, loc_rankings, grp_rankings],
            top_k=top_k,
        )
        extra_loaded: list[tuple[dict, pl.DataFrame]] = []
        extra_optional_cols: list[str] = []
        if extra_ranking_cfgs:
            for extra_cfg in extra_ranking_cfgs:
                extra_rankings, extra_feat = _load_extra_ranking(extra_cfg, positive_requests)
                pool_rankings = _merge_extra_rankings(pool_rankings, extra_rankings)
                extra_loaded.append((extra_cfg, extra_feat))
                print(
                    f"    extra_ranking[{extra_cfg.get('feature_prefix', 'svd')}]: "
                    f"{extra_cfg.get('path')} top_k={extra_cfg.get('top_k', 50)} "
                    f"({time.time() - t0:.1f}с)",
                    flush=True,
                )
        rid_flat: list[str] = []
        item_flat: list[int] = []
        for rid, items in pool_rankings.items():
            for it in items:
                rid_flat.append(rid)
                item_flat.append(int(it))
        pool = pl.DataFrame(
            {
                "request_id": rid_flat,
                "item_id": pl.Series(item_flat, dtype=pl.Int32),
            }
        )
        print(f"  пул: {pool.height} строк ({time.time() - t0:.1f}с)", flush=True)

        req_meta = positive_requests.select(
            [
                "request_id",
                "user_id",
                "anchor_item_id",
                "anchor_microcat_id",
                "anchor_region_id",
                "anchor_location_id",
            ]
        )
        pool = pool.join(req_meta, on="request_id", how="left")

        # Метка релевантности.
        tgt = (
            split.targets.select(
                ["request_id", pl.col("target_item_id").alias("item_id")]
            )
            .unique()
            .with_columns(pl.lit(1, dtype=pl.Int8).alias("rel"))
        )
        pool = pool.join(tgt, on=["request_id", "item_id"], how="left").with_columns(
            pl.col("rel").fill_null(0)
        )

        for extra_cfg, extra_feat in extra_loaded:
            prefix = str(extra_cfg.get("feature_prefix", "svd"))
            rank_col = f"{prefix}_rank"
            optional_here = [
                c
                for c in extra_feat.columns
                if c.startswith(f"{prefix}_") and c != rank_col
            ]
            pool = pool.join(extra_feat, on=["request_id", "item_id"], how="left").with_columns(
                [
                    pl.col(rank_col).is_not_null().cast(pl.Int8).alias(f"in_{prefix}"),
                    pl.col(rank_col).fill_null(101).clip(1, 101).cast(pl.Float32).alias(
                        f"{prefix}_rank_capped"
                    ),
                ]
                + [pl.col(c).fill_null(0).cast(pl.Float32) for c in optional_here]
            ).with_columns(
                (1.0 / (1.0 + pl.col(f"{prefix}_rank_capped"))).cast(pl.Float32).alias(f"{prefix}_rr")
            ).drop(rank_col)
            for c in optional_here:
                if c not in extra_optional_cols:
                    extra_optional_cols.append(c)
            del extra_feat

        # Признаки истории: ранг по score + score/n_events/n_fav/age_h.
        hist_feat = (
            hist_table.sort(["request_id", "score", "item_id"], descending=[False, True, False])
            .with_columns(pl.col("item_id").cum_count().over("request_id").alias("rank_hist"))
            .select(
                [
                    "request_id",
                    "item_id",
                    "rank_hist",
                    pl.col("score").alias("hist_score"),
                    pl.col("n_events").alias("hist_n_events"),
                    pl.col("n_fav").alias("hist_n_fav"),
                    pl.col("age_h").alias("hist_age_h"),
                ]
            )
        )
        if feature_set == "v2":
            hist_v2 = hist_table.select(
                [
                    "request_id",
                    "item_id",
                    pl.col("n_view").alias("hist_n_view"),
                    pl.col("age_view_h").alias("hist_age_view_h"),
                    pl.col("age_fav_h").alias("hist_age_fav_h"),
                    pl.col("first_age_h").alias("hist_first_age_h"),
                    pl.col("span_h").alias("hist_span_h"),
                ]
            )
            hist_feat = hist_feat.join(hist_v2, on=["request_id", "item_id"], how="left")
        hist_size = hist_table.group_by("request_id").len().rename({"len": "hist_pool_size"})
        pool = (
            pool.join(hist_feat, on=["request_id", "item_id"], how="left")
            .join(hist_size, on="request_id", how="left")
            .with_columns(pl.col("rank_hist").is_not_null().cast(pl.Int8).alias("in_hist"))
        )

        # Признаки expansion.
        exp_feat = exp_table.select(
            [
                "request_id",
                "item_id",
                "rank_exp",
                "exp_score",
                "exp_support",
                "exp_max_cnt",
                "exp_max_co_weight",
            ]
        )
        pool = pool.join(exp_feat, on=["request_id", "item_id"], how="left").with_columns(
            pl.col("rank_exp").is_not_null().cast(pl.Int8).alias("in_exp")
        )

        # Признаки anchor i2i: co_count/co_weight и ранг по графу.
        graph_sorted = graph.sort(
            ["anchor_item_id", i2i_score_col, "item_id"], descending=[False, True, False]
        ).with_columns(pl.col("item_id").cum_count().over("anchor_item_id").alias("rank_i2i"))
        gf_cols = [
            "anchor_item_id",
            "item_id",
            pl.col("co_count").alias("i2i_co_count"),
            "rank_i2i",
        ]
        has_i2i_weight = "co_weight" in graph.columns
        if has_i2i_weight:
            gf_cols.append(pl.col("co_weight").alias("i2i_co_weight"))
        i2i_extra_cols: list[str] = []
        has_event_type_weights = "co_msg_weight" in graph.columns
        if has_event_type_weights:
            i2i_extra_cols = [
                "i2i_co_msg_weight",
                "i2i_co_fav_weight",
                "i2i_co_view_weight",
            ]
            gf_cols += [
                pl.col("co_msg_weight").alias("i2i_co_msg_weight"),
                pl.col("co_fav_weight").alias("i2i_co_fav_weight"),
                pl.col("co_view_weight").alias("i2i_co_view_weight"),
            ]
        graph_feat = graph_sorted.select(gf_cols)
        pool = pool.join(graph_feat, on=["anchor_item_id", "item_id"], how="left").with_columns(
            pl.col("rank_i2i").is_not_null().cast(pl.Int8).alias("in_i2i")
        )
        if has_i2i_weight:
            pool = pool.with_columns(pl.col("i2i_co_weight").fill_null(0.0))
        if has_event_type_weights:
            pool = pool.with_columns(
                [pl.col(c).fill_null(0.0) for c in i2i_extra_cols]
            )

        # Опциональное короткое окно co-visitation как дополнительные признаки
        # (H-036): не меняет состав пула, но даёт ранкеру свежий i2i/expansion сигнал.
        short_graph_cfg = cand_cfg.get("extra_short_graph")
        short_feature_cols: list[str] = []
        short_graph_extra_cols: list[str] = []
        if short_graph_cfg:
            short_w = float(short_graph_cfg.get("window_hours", 24))
            short_lag = float(short_graph_cfg.get("snapshot_lag_hours", 0))
            short_snapshot = cutoff_us - int(short_lag * US_PER_HOUR)
            short_k = int(short_graph_cfg.get("top_k", 100))
            short_hist_n = int(short_graph_cfg.get("history_items_per_request", 20))
            short_max_items = int(short_graph_cfg.get("max_items_per_user_group", 10))
            short_weights = short_graph_cfg.get("event_weights") or {
                "view": 1.0,
                "favorite": 2.0,
                "first_text_message": 4.0,
            }
            print(
                f"  строю short_graph (окно {short_w:g}ч, лаг {short_lag:g}ч) ...",
                flush=True,
            )
            short_exp_table, short_exp_info = build_history_expansion_table(
                history_path,
                catalog,
                positive_requests,
                messaged,
                cutoff_us=cutoff_us,
                top_k=short_k,
                history_items_per_request=short_hist_n,
                snapshot_lag_hours=short_lag,
                window_hours=short_w,
                max_items_per_user_group=short_max_items,
                fav_boost=float(short_graph_cfg.get("fav_boost", 2.0)),
                chunk_size=4096,
                graph_version="v2",
                event_weights=short_weights,
                graph_score_col="co_weight",
                older_window_weight=0.0,
            )
            short_exp_feat = short_exp_table.select(
                [
                    "request_id",
                    "item_id",
                    pl.col("rank_exp").alias("rank_exp24"),
                    pl.col("exp_score").alias("exp_score24"),
                    pl.col("exp_support").alias("exp_support24"),
                    pl.col("exp_max_cnt").alias("exp_max_cnt24"),
                    pl.col("exp_max_co_weight").alias("exp_max_co_weight24"),
                ]
            )
            pool = pool.join(short_exp_feat, on=["request_id", "item_id"], how="left")
            pool = pool.with_columns(
                pl.col("rank_exp24").is_not_null().cast(pl.Int8).alias("in_exp24")
            )
            print(
                f"    short_exp: {short_exp_table.height} строк, {short_exp_info} "
                f"({time.time() - t0:.1f}с)",
                flush=True,
            )
            del short_exp_table, short_exp_feat
            short_event_type_features = bool(
                short_graph_cfg.get("event_type_features", False)
            )
            short_graph = build_i2i_graph_weighted(
                history_path,
                catalog,
                short_snapshot,
                window_hours=short_w,
                max_items_per_user_group=short_max_items,
                anchor_item_ids=anchor_ids,
                event_weights=short_weights,
                older_window_weight=0.0,
                event_type_features=short_event_type_features,
            )
            short_graph_sorted = short_graph.sort(
                ["anchor_item_id", "co_weight", "item_id"],
                descending=[False, True, False],
            ).with_columns(
                pl.col("item_id").cum_count().over("anchor_item_id").alias("rank_i2i24")
            )
            short_gf_cols = [
                "anchor_item_id",
                "item_id",
                pl.col("co_weight").alias("i2i_co_weight_24h"),
                pl.col("co_count").alias("i2i_co_count_24h"),
                "rank_i2i24",
            ]
            if "co_msg_weight" in short_graph.columns:
                short_graph_extra_cols = [
                    "i2i_co_msg_weight_24h",
                    "i2i_co_fav_weight_24h",
                    "i2i_co_view_weight_24h",
                ]
                short_gf_cols += [
                    pl.col("co_msg_weight").alias("i2i_co_msg_weight_24h"),
                    pl.col("co_fav_weight").alias("i2i_co_fav_weight_24h"),
                    pl.col("co_view_weight").alias("i2i_co_view_weight_24h"),
                ]
            short_graph_feat = short_graph_sorted.select(short_gf_cols)
            pool = pool.join(short_graph_feat, on=["anchor_item_id", "item_id"], how="left")
            pool = pool.with_columns(
                pl.col("rank_i2i24").is_not_null().cast(pl.Int8).alias("in_i2i24")
            )
            if short_graph_extra_cols:
                pool = pool.with_columns(
                    [pl.col(c).fill_null(0.0) for c in short_graph_extra_cols]
                )
            print(
                f"    short i2i: {short_graph.height} рёбер ({time.time() - t0:.1f}с)",
                flush=True,
            )
            del short_graph, short_graph_sorted, short_graph_feat
            short_feature_cols = [
                "in_exp24",
                "rank_exp24",
                "exp_score24",
                "exp_support24",
                "exp_max_cnt24",
                "exp_max_co_weight24",
                "in_i2i24",
                "rank_i2i24",
                "i2i_co_weight_24h",
                "i2i_co_count_24h",
            ] + list(short_graph_extra_cols)
            pool = pool.with_columns(
                [
                    pl.col("rank_exp24").fill_null(RANK_SENTINEL),
                    pl.col("exp_score24").fill_null(0.0),
                    pl.col("exp_support24").fill_null(0),
                    pl.col("exp_max_cnt24").fill_null(0),
                    pl.col("exp_max_co_weight24").fill_null(0.0),
                    pl.col("rank_i2i24").fill_null(RANK_SENTINEL),
                    pl.col("i2i_co_weight_24h").fill_null(0.0),
                    pl.col("i2i_co_count_24h").fill_null(0),
                ]
            )

        # Ранги в popularity-источниках.
        pool = (
            pool.join(
                _rankings_rank_frame(loc_rankings, "rank_loc"),
                on=["request_id", "item_id"],
                how="left",
            )
            .join(
                _rankings_rank_frame(grp_rankings, "rank_grp"),
                on=["request_id", "item_id"],
                how="left",
            )
            .with_columns(
                [
                    pl.col("rank_loc").is_not_null().cast(pl.Int8).alias("in_loc"),
                    pl.col("rank_grp").is_not_null().cast(pl.Int8).alias("in_grp"),
                ]
            )
        )

        # Популярность кандидата и anchor на снапшоте (views).
        counts = builders.counts(snapshot_cutoff_us, "view").select(["item_id", "popularity"])
        pool = pool.join(
            counts.rename({"popularity": "item_popularity"}), on="item_id", how="left"
        ).join(
            counts.rename({"item_id": "anchor_item_id", "popularity": "anchor_popularity"}),
            on="anchor_item_id",
            how="left",
        )

        # Совпадение локации кандидата с anchor + опциональные гео-признаки.
        cat_loc = catalog.select(["item_id", "location_id"]).rename({"location_id": "cand_location_id"})
        pool = pool.join(cat_loc, on="item_id", how="left").with_columns(
            (pl.col("cand_location_id") == pl.col("anchor_location_id"))
            .cast(pl.Int8)
            .alias("loc_match")
        )
        affinity_feature_cols: list[str] = []
        group_affinity_enabled = bool(ranker_cfg.get("group_affinity_features"))
        if group_affinity_enabled:
            print("  строю group_affinity_features (локация пользователя + размеры групп) ...", flush=True)
            group_stats = build_catalog_group_stats(catalog).rename(
                {
                    "microcat_id": "anchor_microcat_id",
                    "region_id": "anchor_region_id",
                    "location_id": "cand_location_id",
                }
            )
            pool = pool.join(
                group_stats,
                on=["anchor_microcat_id", "anchor_region_id", "cand_location_id"],
                how="left",
            )
            user_loc = build_user_location_affinity(
                history_path,
                positive_requests,
                max_locations_per_request=50,
            ).rename({"location_id": "cand_location_id"})
            pool = pool.join(
                user_loc,
                on=["request_id", "cand_location_id"],
                how="left",
            )
            affinity_feature_cols = list(CATALOG_GROUP_FEATURES) + list(
                LOCATION_AFFINITY_FEATURES
            )
            pool = pool.with_columns(
                [pl.col(c).fill_null(0.0).cast(pl.Float32) for c in affinity_feature_cols]
            )
        pool = pool.drop("cand_location_id", "anchor_location_id")

        v2_fill_cols: list[pl.Expr] = []
        v2_extra_cols: list[str] = []
        if feature_set == "v2":
            print("  строю item activity stats v2 ...", flush=True)
            recent_conv_activity = (
                str(ranker_cfg.get("activity_features", "")) == "recent_conversion"
            )
            liveness_enabled = bool(ranker_cfg.get("liveness_features"))
            short_activity_windows = [
                float(x) for x in (ranker_cfg.get("short_activity_windows") or [])
            ]
            if short_activity_windows:
                missing_short = [
                    w
                    for w in (6.0, 12.0)
                    if all(abs(w - x) > 1e-9 for x in short_activity_windows)
                ]
                if missing_short:
                    raise SystemExit(
                        "short_activity_windows сейчас поддерживает окна 6ч и 12ч"
                    )
            extra_windows = [w for w in short_activity_windows if abs(w - 24.0) > 1e-9]
            if liveness_enabled:
                for w in (3.0, 72.0, 168.0):
                    if all(abs(w - x) > 1e-9 for x in extra_windows):
                        extra_windows.append(w)
            act = build_item_activity_stats(
                history_path,
                snapshot_cutoff_us,
                recent_window_hours=24.0,
                extra_window_hours=extra_windows,
            )
            act_exprs = [
                ((snapshot_cutoff_us - pl.col("last_t")) / 3.6e9).alias("age_last_h"),
                ((snapshot_cutoff_us - pl.col("first_t")) / 3.6e9).alias("age_first_h"),
                (pl.col("views_24h") / (pl.col("views_all") + 1.0)).alias("share_24h"),
                (
                    pl.col("favs_24h").cast(pl.Float64)
                    / (pl.col("views_24h").cast(pl.Float64) + 1.0)
                ).alias("fav_rate_24h"),
                (
                    pl.col("msgs_24h").cast(pl.Float64)
                    / (pl.col("views_24h").cast(pl.Float64) + 1.0)
                ).alias("msg_rate_24h"),
            ]
            if liveness_enabled:
                from avito_i2i.features.liveness import build_item_liveness_stats

                print("  строю item liveness stats (unique users / returns) ...", flush=True)
                live = build_item_liveness_stats(history_path, snapshot_cutoff_us)
                # Оставляем только нужные колонки, чтобы не раздувать join с act.
                act = act.join(live, on="item_id", how="left")
                del live
                act = act.with_columns(
                    [
                        pl.col(c).fill_null(0)
                        for c in (
                            "views_unique_all",
                            "views_unique_24h",
                            "views_unique_168h",
                            "favs_unique_all",
                            "favs_unique_24h",
                            "msgs_unique_all",
                            "msgs_unique_24h",
                        )
                    ]
                )
                act_exprs.extend(
                    [
                        (pl.col("views_all") / (pl.col("views_unique_all") + 1.0)).alias(
                            "views_per_user_all"
                        ),
                        (pl.col("views_24h") / (pl.col("views_unique_24h") + 1.0)).alias(
                            "views_per_user_24h"
                        ),
                        (pl.col("views_168h") / (pl.col("views_unique_168h") + 1.0)).alias(
                            "views_per_user_168h"
                        ),
                        (pl.col("favs_all") / (pl.col("views_unique_all") + 1.0)).alias(
                            "favs_per_user_all"
                        ),
                        (pl.col("msgs_all") / (pl.col("views_unique_all") + 1.0)).alias(
                            "msgs_per_user_all"
                        ),
                        ((pl.col("views_3h") + 1.0) / (pl.col("views_24h") + 1.0)).alias(
                            "views_accel_3_24"
                        ),
                        ((pl.col("views_24h") + 1.0) / (pl.col("views_168h") + 1.0)).alias(
                            "views_accel_24_168"
                        ),
                        pl.when(pl.col("msgs_last_t").is_not_null())
                        .then((snapshot_cutoff_us - pl.col("msgs_last_t")) / 3.6e9)
                        .otherwise(pl.lit(AGE_SENTINEL))
                        .alias("msgs_age_last_h"),
                    ]
                )
            if short_activity_windows:
                act_exprs.extend(
                    [
                        (pl.col("views_6h") / (pl.col("views_24h") + 1.0)).alias(
                            "views_ratio_6_24"
                        ),
                        (pl.col("views_12h") / (pl.col("views_24h") + 1.0)).alias(
                            "views_ratio_12_24"
                        ),
                        (
                            pl.col("favs_6h").cast(pl.Float64)
                            / (pl.col("views_6h").cast(pl.Float64) + 1.0)
                        ).alias("fav_rate_6h"),
                        (
                            pl.col("msgs_6h").cast(pl.Float64)
                            / (pl.col("views_6h").cast(pl.Float64) + 1.0)
                        ).alias("msg_rate_6h"),
                    ]
                )
            act = act.with_columns(act_exprs)
            cand_cols = [
                "item_id",
                pl.col("views_all").alias("item_views_all"),
                pl.col("views_24h").alias("item_views_24h"),
                pl.col("favs_all").alias("item_favs_all"),
                pl.col("msgs_all").alias("item_msgs_all"),
                pl.col("age_last_h").alias("item_age_last_h"),
                pl.col("age_first_h").alias("item_age_first_h"),
                pl.col("share_24h").alias("item_share_24h"),
            ]
            anchor_cols = [
                pl.col("item_id").alias("anchor_item_id"),
                pl.col("views_all").alias("anchor_views_all"),
                pl.col("views_24h").alias("anchor_views_24h"),
                pl.col("favs_all").alias("anchor_favs_all"),
                pl.col("msgs_all").alias("anchor_msgs_all"),
                pl.col("age_last_h").alias("anchor_age_last_h"),
                pl.col("age_first_h").alias("anchor_age_first_h"),
                pl.col("share_24h").alias("anchor_share_24h"),
            ]
            if recent_conv_activity:
                cand_cols.extend(
                    [
                        pl.col("favs_24h").alias("item_favs_24h"),
                        pl.col("msgs_24h").alias("item_msgs_24h"),
                        pl.col("fav_rate_24h").alias("item_fav_rate_24h"),
                        pl.col("msg_rate_24h").alias("item_msg_rate_24h"),
                    ]
                )
                anchor_cols.extend(
                    [
                        pl.col("favs_24h").alias("anchor_favs_24h"),
                        pl.col("msgs_24h").alias("anchor_msgs_24h"),
                        pl.col("fav_rate_24h").alias("anchor_fav_rate_24h"),
                        pl.col("msg_rate_24h").alias("anchor_msg_rate_24h"),
                    ]
                )
            if short_activity_windows:
                cand_cols.extend(
                    [
                        pl.col("views_6h").alias("item_views_6h"),
                        pl.col("views_12h").alias("item_views_12h"),
                        pl.col("views_ratio_6_24").alias("item_views_ratio_6_24"),
                        pl.col("favs_6h").alias("item_favs_6h"),
                        pl.col("msgs_6h").alias("item_msgs_6h"),
                        pl.col("fav_rate_6h").alias("item_fav_rate_6h"),
                        pl.col("msg_rate_6h").alias("item_msg_rate_6h"),
                    ]
                )
                anchor_cols.extend(
                    [
                        pl.col("views_6h").alias("anchor_views_6h"),
                        pl.col("views_12h").alias("anchor_views_12h"),
                        pl.col("views_ratio_6_24").alias("anchor_views_ratio_6_24"),
                        pl.col("msgs_6h").alias("anchor_msgs_6h"),
                        pl.col("msg_rate_6h").alias("anchor_msg_rate_6h"),
                    ]
                )
            live_item_cols: list[str] = []
            live_anchor_cols: list[str] = []
            if liveness_enabled:
                live_pairs = [
                    ("views_unique_all", "views_unique_all"),
                    ("views_unique_24h", "views_unique_24h"),
                    ("views_unique_168h", "views_unique_168h"),
                    ("favs_unique_all", "favs_unique_all"),
                    ("favs_unique_24h", "favs_unique_24h"),
                    ("msgs_unique_all", "msgs_unique_all"),
                    ("msgs_unique_24h", "msgs_unique_24h"),
                    ("views_per_user_all", "views_per_user_all"),
                    ("views_per_user_24h", "views_per_user_24h"),
                    ("views_per_user_168h", "views_per_user_168h"),
                    ("favs_per_user_all", "favs_per_user_all"),
                    ("msgs_per_user_all", "msgs_per_user_all"),
                    ("views_3h", "views_3h"),
                    ("views_72h", "views_72h"),
                    ("views_168h", "views_168h"),
                    ("favs_3h", "favs_3h"),
                    ("favs_72h", "favs_72h"),
                    ("msgs_3h", "msgs_3h"),
                    ("msgs_72h", "msgs_72h"),
                    ("views_accel_3_24", "views_accel_3_24"),
                    ("views_accel_24_168", "views_accel_24_168"),
                    ("msgs_age_last_h", "msgs_age_last_h"),
                ]
                for src, suffix in live_pairs:
                    item_name = f"item_{suffix}"
                    anchor_name = f"anchor_{suffix}"
                    live_item_cols.append(item_name)
                    live_anchor_cols.append(anchor_name)
                    cand_cols.append(pl.col(src).alias(item_name))
                    anchor_cols.append(pl.col(src).alias(anchor_name))
            cand_act = act.select(cand_cols)
            pool = pool.join(cand_act, on="item_id", how="left")
            anchor_act = act.select(anchor_cols)
            pool = pool.join(anchor_act, on="anchor_item_id", how="left")
            del act, cand_act, anchor_act
            v2_extra_cols = [
                "hist_n_view",
                "hist_age_view_h",
                "hist_age_fav_h",
                "hist_first_age_h",
                "hist_span_h",
                "item_views_all",
                "item_views_24h",
                "item_favs_all",
                "item_msgs_all",
                "item_age_last_h",
                "item_age_first_h",
                "item_share_24h",
                "anchor_views_all",
                "anchor_views_24h",
                "anchor_favs_all",
                "anchor_msgs_all",
                "anchor_age_last_h",
                "anchor_age_first_h",
                "anchor_share_24h",
            ]
            v2_fill_cols = [
                pl.col("hist_n_view").fill_null(0),
                pl.col("hist_age_view_h").fill_null(AGE_SENTINEL),
                pl.col("hist_age_fav_h").fill_null(AGE_SENTINEL),
                pl.col("hist_first_age_h").fill_null(AGE_SENTINEL),
                pl.col("hist_span_h").fill_null(0.0),
                pl.col("item_views_all").fill_null(0),
                pl.col("item_views_24h").fill_null(0),
                pl.col("item_favs_all").fill_null(0),
                pl.col("item_msgs_all").fill_null(0),
                pl.col("item_age_last_h").fill_null(AGE_SENTINEL),
                pl.col("item_age_first_h").fill_null(AGE_SENTINEL),
                pl.col("item_share_24h").fill_null(0.0),
                pl.col("anchor_views_all").fill_null(0),
                pl.col("anchor_views_24h").fill_null(0),
                pl.col("anchor_favs_all").fill_null(0),
                pl.col("anchor_msgs_all").fill_null(0),
                pl.col("anchor_age_last_h").fill_null(AGE_SENTINEL),
                pl.col("anchor_age_first_h").fill_null(AGE_SENTINEL),
                pl.col("anchor_share_24h").fill_null(0.0),
            ]
            if recent_conv_activity:
                recent_conv_cols = [
                    "item_favs_24h",
                    "item_msgs_24h",
                    "item_fav_rate_24h",
                    "item_msg_rate_24h",
                    "anchor_favs_24h",
                    "anchor_msgs_24h",
                    "anchor_fav_rate_24h",
                    "anchor_msg_rate_24h",
                ]
                v2_extra_cols = v2_extra_cols + recent_conv_cols
                v2_fill_cols = v2_fill_cols + [
                    pl.col(c).fill_null(0) for c in recent_conv_cols
                ]
            if short_activity_windows:
                short_act_cols = [
                    "item_views_6h",
                    "item_views_12h",
                    "item_views_ratio_6_24",
                    "item_favs_6h",
                    "item_msgs_6h",
                    "item_fav_rate_6h",
                    "item_msg_rate_6h",
                    "anchor_views_6h",
                    "anchor_views_12h",
                    "anchor_views_ratio_6_24",
                    "anchor_msgs_6h",
                    "anchor_msg_rate_6h",
                ]
                v2_extra_cols = v2_extra_cols + short_act_cols
                v2_fill_cols = v2_fill_cols + [
                    pl.col(c).fill_null(0) for c in short_act_cols
                ]
            if liveness_enabled:
                live_cols = live_item_cols + live_anchor_cols
                v2_extra_cols = v2_extra_cols + live_cols
                v2_fill_cols = v2_fill_cols + [
                    pl.col(c).fill_null(
                        AGE_SENTINEL if c.endswith("_msgs_age_last_h") else 0
                    )
                    for c in live_cols
                ]

        user_activity_enabled = bool(ranker_cfg.get("user_activity_features"))
        if user_activity_enabled:
            print("  строю user_activity_features (до anchor_view_offset_us) ...", flush=True)
            user_feat = build_user_activity_features(history_path, positive_requests)
            pool = pool.join(user_feat, on="request_id", how="left")
            del user_feat
            pool = pool.with_columns(
                [
                    pl.col(c).fill_null(99_999.0 if c == "user_age_last_h" else 0).alias(c)
                    for c in USER_ACTIVITY_FEATURES
                ]
            )
            if feature_set == "v2":
                v2_extra_cols = v2_extra_cols + list(USER_ACTIVITY_FEATURES)

        feature_cols = [
            "in_hist",
            "rank_hist",
            "hist_score",
            "hist_n_events",
            "hist_n_fav",
            "hist_age_h",
            "in_exp",
            "rank_exp",
            "exp_score",
            "exp_support",
            "exp_max_cnt",
            "exp_max_co_weight",
            "in_i2i",
            "rank_i2i",
            "i2i_co_count",
            "in_loc",
            "rank_loc",
            "in_grp",
            "rank_grp",
            "item_popularity",
            "anchor_popularity",
            "loc_match",
            "hist_pool_size",
        ]
        if feature_set == "v2":
            feature_cols = feature_cols + v2_extra_cols
        if has_i2i_weight:
            feature_cols.append("i2i_co_weight")
        feature_cols = feature_cols + affinity_feature_cols
        feature_cols = feature_cols + i2i_extra_cols
        feature_cols = feature_cols + short_feature_cols
        if user_activity_enabled and feature_set != "v2":
            feature_cols = feature_cols + list(USER_ACTIVITY_FEATURES)
        # Заполнение пропусков.
        del hist_table, exp_table, exp_rankings, loc_rankings, grp_rankings, pool_rankings
        pool = pool.with_columns(
            [
                pl.col("rank_hist").fill_null(RANK_SENTINEL),
                pl.col("rank_exp").fill_null(RANK_SENTINEL),
                pl.col("rank_i2i").fill_null(RANK_SENTINEL),
                pl.col("rank_loc").fill_null(RANK_SENTINEL),
                pl.col("rank_grp").fill_null(RANK_SENTINEL),
                pl.col("hist_score").fill_null(0.0),
                pl.col("hist_n_events").fill_null(0),
                pl.col("hist_n_fav").fill_null(0),
                pl.col("hist_age_h").fill_null(AGE_SENTINEL),
                pl.col("exp_score").fill_null(0.0),
                pl.col("exp_support").fill_null(0),
                pl.col("exp_max_cnt").fill_null(0),
                pl.col("exp_max_co_weight").fill_null(0.0),
                pl.col("i2i_co_count").fill_null(0),
                pl.col("item_popularity").fill_null(0),
                pl.col("anchor_popularity").fill_null(0),
                pl.col("hist_pool_size").fill_null(0),
            ]
            + v2_fill_cols
        )
        if feature_set == "v2":
            pool = pool.with_columns(
                [
                    (pl.col("exp_score") / (pl.col("hist_pool_size") + 1.0)).alias(
                        "exp_score_per_hist"
                    ),
                    (pl.col("exp_score") / (pl.col("exp_support") + 1.0)).alias(
                        "exp_score_per_support"
                    ),
                    (pl.col("in_hist") * pl.col("in_exp")).alias("hist_x_exp"),
                    (pl.col("in_i2i") * pl.col("in_hist")).alias("i2i_x_hist"),
                    (pl.col("in_hist") * (pl.col("hist_n_fav") > 0).cast(pl.Int8)).alias(
                        "hist_fav_flag"
                    ),
                ]
            )
            feature_cols = feature_cols + [
                "exp_score_per_hist",
                "exp_score_per_support",
                "hist_x_exp",
                "i2i_x_hist",
                "hist_fav_flag",
            ]
        for extra_cfg in extra_ranking_cfgs:
            prefix = str(extra_cfg.get("feature_prefix", "svd"))
            feature_cols = feature_cols + [
                f"in_{prefix}",
                f"{prefix}_rank_capped",
                f"{prefix}_rr",
            ]
        feature_cols = feature_cols + [
            c for c in extra_optional_cols if c not in feature_cols
        ]
        for c in feature_cols:
            pool = pool.with_columns(pl.col(c).cast(pl.Float32))

        # qidx для группировки запросов.
        qindex = positive_requests.select("request_id").with_row_index("qidx").with_columns(
            pl.col("qidx").cast(pl.Int32)
        )
        pool = pool.join(qindex, on="request_id", how="left")
        print(f"  признаки собраны: {pool.height} x {pool.width} ({time.time() - t0:.1f}с)", flush=True)

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            pool.select(["request_id", "user_id", "item_id", "rel", "qidx"] + feature_cols).write_parquet(cache_path)
            meta_path = cache_path.with_suffix(cache_path.suffix + ".meta.json")
            meta_path.write_text(
                json.dumps(
                    {
                        "feature_cols": feature_cols,
                        "feature_set": feature_set,
                        "cache_signature": cache_signature,
                        "cache_signature_version": 2,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"  датасет сохранён в кэш: {cache_path}", flush=True)
    if args.cache_only:
        if cache_path is None:
            raise SystemExit("--cache-only требует ranker.dataset_cache в конфиге")
        print(f"  cache-only: готово ({time.time() - t0:.1f}с)", flush=True)
        return 0
    if seq_graph_cfg:
        seq_cache = Path(str(seq_graph_cfg.get("cache", "cache/seq_graph_T96.parquet"))).expanduser()
        if not seq_cache.is_absolute():
            seq_cache = work_dir() / seq_cache
        if seq_cache.exists():
            seq_feat = pl.read_parquet(seq_cache)
        else:
            seq_lag = float(seq_graph_cfg.get("snapshot_lag_hours", 6))
            seq_snapshot = cutoff_us - int(seq_lag * US_PER_HOUR)
            seq_anchors = positive_requests["anchor_item_id"].unique().to_list()
            seq_feat = build_time_aware_pair_features(
                history_path,
                catalog,
                seq_anchors,
                seq_snapshot,
                window_hours=float(seq_graph_cfg.get("window_hours", 168.0)),
                max_items_per_user_group=int(seq_graph_cfg.get("max_items_per_user_group", 10)),
                event_weights=seq_graph_cfg.get("event_weights"),
            )
            seq_cache.parent.mkdir(parents=True, exist_ok=True)
            seq_feat.write_parquet(seq_cache, compression="zstd")
        pool = pool.join(
            positive_requests.select(["request_id", "anchor_item_id"]),
            on="request_id",
            how="left",
        ).join(seq_feat, on=["anchor_item_id", "item_id"], how="left").drop("anchor_item_id")
        pool = pool.with_columns(
            [
                pl.col(name).fill_null(0).cast(pl.Float32).alias(name)
                for name in SEQ_FEATURES
            ]
        )
        del seq_feat
        feature_cols = feature_cols + list(SEQ_FEATURES)
        print(
            f"  добавлены extra_seq_graph: +{len(SEQ_FEATURES)} признаков "
            f"(итого {len(feature_cols)}, {time.time() - t0:.1f}с)",
            flush=True,
        )

    if extra_rank_feature_cfg:
        rank_feat = _load_extra_rank_feature(extra_rank_feature_cfg, positive_requests)
        pool = (
            pool.join(rank_feat, on=["qidx", "item_id"], how="left")
            .with_columns(
                [
                    pl.col("svd_rank300").is_not_null().cast(pl.Int8).alias("in_svd300"),
                    pl.col("svd_rank300")
                    .fill_null(301)
                    .clip(1, 301)
                    .cast(pl.Float32)
                    .alias("svd_rank300_capped"),
                ]
            )
            .with_columns(
                (1.0 / (1.0 + pl.col("svd_rank300_capped")))
                .cast(pl.Float32)
                .alias("svd_rr300")
            )
            .drop("svd_rank300")
        )
        feature_cols = feature_cols + ["in_svd300", "svd_rank300_capped", "svd_rr300"]
        del rank_feat
        print(
            f"  добавлены extra_rank_feature: +3 признака (итого {len(feature_cols)}, "
            f"{time.time() - t0:.1f}с)",
            flush=True,
        )

    derived_features = ranker_cfg.get("derived_features")
    if derived_features:
        pool, derived_cols = _add_derived_features(pool, feature_cols, str(derived_features))
        feature_cols = feature_cols + derived_cols
        print(
            f"  добавлены derived_features={derived_features}: +{len(derived_cols)} признаков "
            f"(итого {len(feature_cols)}, {time.time() - t0:.1f}с)",
            flush=True,
        )

    if infer_mode:
        if not args.models_dir:
            raise SystemExit("--infer-requests требует --models-dir")
        models_dir = Path(str(args.models_dir)).expanduser()
        if not models_dir.is_absolute():
            models_dir = ROOT / models_dir
        output_path = Path(str(args.output)).expanduser()
        if not output_path.is_absolute():
            output_path = ROOT / output_path
        _score_test_pool_and_write(
            pool,
            feature_cols,
            positive_requests,
            catalog,
            messaged_by_user,
            models_dir,
            ranker_cfg,
            output_path,
            request_ids_order,
            top_out=int(args.top_out),
        )
        print(f"[{exp_id}] inference готово за {time.time() - t0:.1f}с", flush=True)
        return 0

    # OOF GroupKFold по user_id.
    n_folds = int(ranker_cfg.get("n_folds", 5))
    seed = int(ranker_cfg.get("seed", 42))
    rng = np.random.default_rng(seed)
    users_arr = np.asarray(users_list)
    perm = rng.permutation(len(users_arr))
    fold_map = {int(users_arr[idx]): int(pos % n_folds) for pos, idx in enumerate(perm)}
    fold_df = pl.DataFrame(
        {
            "user_id": [int(x) for x in users_arr],
            "fold": [fold_map[int(x)] for x in users_arr],
        }
    )
    pool = pool.join(fold_df, on="user_id", how="left", maintain_order="left")

    X = pool.select(feature_cols).to_numpy().astype(np.float32, copy=False)
    y = pool["rel"].to_numpy().astype(np.int32, copy=False)
    qidx_arr = pool["qidx"].to_numpy().astype(np.int64, copy=False)
    fold_arr = pool["fold"].to_numpy().astype(np.int32, copy=False)
    n_rows = len(pool)
    # Оставляем лёгкую таблицу для оценки/ранжирования и освобождаем
    # признаковый DataFrame до обучения моделей (экономия ~4 ГБ RAM).
    pool_eval = pool.select(["qidx", "item_id", "rel", "user_id"]).clone()
    del pool
    max_neg = int(ranker_cfg.get("max_negatives_per_request", 25))
    if ranker_cfg.get("kind") == "lightgbm_lambdarank":
        model_specs = [dict(ranker_cfg, name=ranker_cfg.get("name", "lightgbm_lambdarank"))]
    elif ranker_cfg.get("kind") in ("lightgbm_ensemble", "gbdt_ensemble"):
        model_specs = list(ranker_cfg.get("models", []))
        if not model_specs:
            raise SystemExit("lightgbm_ensemble/gbdt_ensemble требует непустой список ranker.models")
    else:
        raise SystemExit(f"Неизвестный ranker.kind: {ranker_cfg.get('kind')!r}")

    # Один и тот же OOF-сплит и подвыборка негативов для всех моделей ансамбля.
    fold_samples = {}
    for fold in range(n_folds):
        tr_mask = fold_arr != fold
        va_mask = ~tr_mask
        tr_idx = np.flatnonzero(tr_mask)
        va_idx = np.flatnonzero(va_mask)
        tr_y = y[tr_idx]
        tr_q = qidx_arr[tr_idx]
        pos_q = np.unique(tr_q[tr_y == 1])
        if pos_q.size == 0:
            raise RuntimeError("В обучающем фолде нет положительных кандидатов")
        keep_q = np.isin(tr_q, pos_q)
        tr_idx = tr_idx[keep_q]
        tr_y = y[tr_idx]
        tr_q = qidx_arr[tr_idx]
        n_queries = int(pos_q.size)
        neg_mean = max(float(np.sum(tr_y == 0)) / max(n_queries, 1), 1.0)
        neg_prob = min(1.0, max_neg / neg_mean)
        rnd = rng.random(len(tr_idx))
        sample_mask = (tr_y == 1) | (rnd < neg_prob)
        tr_idx = tr_idx[sample_mask]
        tr_y = y[tr_idx]
        tr_q = qidx_arr[tr_idx]
        order = np.argsort(tr_q, kind="stable")
        tr_idx = tr_idx[order]
        tr_y = tr_y[order]
        tr_q = tr_q[order]
        _, group_sizes = np.unique(tr_q, return_counts=True)
        fold_samples[fold] = (tr_idx, tr_y, tr_q, group_sizes, va_idx)

    model_oof_scores: dict[str, np.ndarray] = {}
    model_gains_sum: dict[str, np.ndarray] = {}
    model_gains_count: dict[str, int] = {}
    primary_model = None
    for spec in model_specs:
        name = str(spec.get("name", spec.get("objective", "model")))
        library = str(spec.get("library", ranker_cfg.get("library", "lightgbm"))).lower()
        objective = str(spec.get("objective", ranker_cfg.get("objective", "lambdarank")))
        seed_i = int(spec.get("seed", ranker_cfg.get("seed", 42)))
        rounds_i = int(spec.get("num_boost_round", ranker_cfg.get("num_boost_round", 150)))
        oof_i = np.zeros(n_rows, dtype=np.float32)
        last_model_i = None
        if library == "catboost":
            from catboost import CatBoostClassifier, CatBoostRanker

            common_cb = dict(
                iterations=rounds_i,
                learning_rate=float(spec.get("learning_rate", ranker_cfg.get("learning_rate", 0.05))),
                depth=int(spec.get("depth", ranker_cfg.get("depth", 6))),
                l2_leaf_reg=float(spec.get("l2_leaf_reg", ranker_cfg.get("l2_leaf_reg", 5.0))),
                random_seed=seed_i,
                thread_count=int(spec.get("thread_count", ranker_cfg.get("thread_count", 20))),
                allow_writing_files=False,
                verbose=False,
                bootstrap_type="Bernoulli",
                subsample=float(spec.get("subsample", ranker_cfg.get("subsample", 0.8))),
                rsm=float(
                    spec.get(
                        "rsm",
                        spec.get("colsample_bytree", ranker_cfg.get("colsample_bytree", 0.8)),
                    )
                ),
                border_count=int(spec.get("border_count", ranker_cfg.get("border_count", 127))),
            )
            loss_map = {
                "yetirank": "YetiRank",
                "yetirankpairwise": "YetiRankPairwise",
                "querysoftmax": "QuerySoftMax",
                "pairlogit": "PairLogit",
            }
            if objective == "binary":
                catboost_loss = "Logloss"
            elif objective in loss_map:
                catboost_loss = loss_map[objective]
            else:
                raise SystemExit(f"Неизвестная CatBoost-цель: {objective!r}")
            for fold in range(n_folds):
                tr_idx, tr_y, tr_q, group_sizes, va_idx = fold_samples[fold]
                if objective == "binary":
                    model_i = CatBoostClassifier(
                        loss_function=catboost_loss,
                        eval_metric="Logloss",
                        **common_cb,
                    )
                    model_i.fit(X[tr_idx], tr_y)
                    pred = model_i.predict_proba(X[va_idx])[:, 1]
                else:
                    model_i = CatBoostRanker(loss_function=catboost_loss, **common_cb)
                    model_i.fit(X[tr_idx], tr_y, group_id=tr_q)
                    pred = model_i.predict(X[va_idx])
                last_model_i = model_i
                oof_i[va_idx] = np.asarray(pred, dtype=np.float32).reshape(-1)
                gains_i = _model_feature_gains(model_i, len(feature_cols))
                if gains_i is not None:
                    model_gains_sum[name] = model_gains_sum.get(
                        name, np.zeros(len(feature_cols), dtype=np.float64)
                    ) + gains_i
                    model_gains_count[name] = model_gains_count.get(name, 0) + 1
                print(
                    f"  model {name} fold {fold}: library=catboost objective={objective}, "
                    f"train_rows={len(tr_idx)}, groups={len(group_sizes)}, "
                    f"val_rows={len(va_idx)} ({time.time() - t0:.1f}с)",
                    flush=True,
                )
        else:
            if objective == "lambdarank":
                params = {
                    "objective": "lambdarank",
                    "metric": "ndcg",
                    "ndcg_eval_at": [k_ndcg],
                    "label_gain": [0, 1],
                }
            elif objective == "binary":
                params = {"objective": "binary", "metric": "binary_logloss"}
            else:
                params = {"objective": objective}
            params.update(
                {
                    "learning_rate": float(spec.get("learning_rate", ranker_cfg.get("learning_rate", 0.05))),
                    "num_leaves": int(spec.get("num_leaves", ranker_cfg.get("num_leaves", 31))),
                    "min_child_samples": int(spec.get("min_child_samples", ranker_cfg.get("min_child_samples", 50))),
                    "subsample": float(spec.get("subsample", ranker_cfg.get("subsample", 0.8))),
                    "subsample_freq": 1,
                    "colsample_bytree": float(spec.get("colsample_bytree", ranker_cfg.get("colsample_bytree", 0.8))),
                    "n_jobs": int(spec.get("n_jobs", ranker_cfg.get("n_jobs", 20))),
                    "verbosity": -1,
                    "seed": seed_i,
                }
            )
            for fold in range(n_folds):
                tr_idx, tr_y, tr_q, group_sizes, va_idx = fold_samples[fold]
                if objective == "lambdarank":
                    dtrain = lgb.Dataset(X[tr_idx], label=tr_y, group=group_sizes, free_raw_data=True)
                else:
                    dtrain = lgb.Dataset(X[tr_idx], label=tr_y, free_raw_data=True)
                model_i = lgb.train(params, dtrain, num_boost_round=rounds_i)
                last_model_i = model_i
                oof_i[va_idx] = model_i.predict(X[va_idx]).astype(np.float32)
                gains_i = _model_feature_gains(model_i, len(feature_cols))
                if gains_i is not None:
                    model_gains_sum[name] = model_gains_sum.get(
                        name, np.zeros(len(feature_cols), dtype=np.float64)
                    ) + gains_i
                    model_gains_count[name] = model_gains_count.get(name, 0) + 1
                print(
                    f"  model {name} fold {fold}: library=lightgbm objective={objective}, "
                    f"train_rows={len(tr_idx)}, groups={len(group_sizes)}, "
                    f"val_rows={len(va_idx)} ({time.time() - t0:.1f}с)",
                    flush=True,
                )
        model_oof_scores[name] = oof_i
        if primary_model is None:
            primary_model = last_model_i

    if len(model_oof_scores) == 1:
        oof_scores = next(iter(model_oof_scores.values()))
    else:
        blend_cfg = ranker_cfg.get("blend", {"kind": "zscore_avg"})
        blend_kind = str(blend_cfg.get("kind", "zscore_avg"))
        if blend_kind != "zscore_avg":
            raise SystemExit(f"Неизвестный тип смешивания ансамбля: {blend_kind!r}")
        blend_weights = blend_cfg.get("weights")
        names = list(model_oof_scores.keys())
        if blend_weights is None:
            blend_weights = [1.0] * len(names)
        if len(blend_weights) != len(names):
            raise SystemExit("Число весов blend не совпадает с числом моделей")
        counts = np.bincount(qidx_arr)
        row_counts = np.maximum(counts[qidx_arr], 1)
        z_sum = np.zeros(n_rows, dtype=np.float64)
        for name, weight in zip(names, blend_weights):
            sc64 = model_oof_scores[name].astype(np.float64)
            mean = np.bincount(qidx_arr, weights=sc64) / np.maximum(counts, 1)
            var = (
                np.bincount(qidx_arr, weights=sc64 * sc64) / np.maximum(counts, 1)
                - mean * mean
            )
            std = np.sqrt(np.maximum(var, 1e-12))
            z_sum += float(weight) * (sc64 - mean[qidx_arr]) / std[qidx_arr]
        oof_scores = (z_sum / max(sum(float(w) for w in blend_weights), 1e-12)).astype(np.float32)

    last_model = primary_model

    model_metrics: dict[str, dict[str, float]] = {}
    for name, scores_i in model_oof_scores.items():
        rankings_i = _rankings_from_scores(pool_eval, positive_requests, scores_i)
        metrics_i = evaluate_queries(
            rankings_i, relevant, k_ndcg=k_ndcg, k_recall=k_recall, total_queries=split.n_requests
        )
        model_metrics[name] = {
            "ndcg_at_10_mean_positive": float(metrics_i["ndcg_at_k_mean_positive"]),
            "recall_at_100_mean_positive": float(metrics_i["recall_at_k_mean_positive"]),
        }
        print(
            f"  model {name} OOF: NDCG@10={model_metrics[name]['ndcg_at_10_mean_positive']:.6f}, "
            f"Recall@100={model_metrics[name]['recall_at_100_mean_positive']:.6f}",
            flush=True,
        )

    # OOF-ранжирование пула по score (tie — item_id).
    rankings = _rankings_from_scores(pool_eval, positive_requests, oof_scores)

    metrics = evaluate_queries(
        rankings, relevant, k_ndcg=k_ndcg, k_recall=k_recall, total_queries=split.n_requests
    )
    n_positive = len(relevant)
    hit10 = sum(
        1 for q, rel in relevant.items() if any(it in rel for it in rankings.get(q, [])[:k_ndcg])
    ) / max(n_positive, 1)
    # Ограничения проверяем на top-100 ранжированного списка (кандидатная
    # стадия/Recall@100); расширенный пул может содержать >100 строк.
    constraint_rankings = {q: items[:k_recall] for q, items in rankings.items()}
    constraints = _check_constraints(
        positive_requests, constraint_rankings, catalog, messaged_by_user
    )

    out_dir = run_dir(exp_id, create=True)
    if ranker_cfg.get("save_oof"):
        for name, scores_i in model_oof_scores.items():
            np.save(out_dir / f"oof_{name}.npy", scores_i.astype(np.float32))
        np.savez_compressed(
            out_dir / "oof_scores.npz",
            **{name: scores_i.astype(np.float32) for name, scores_i in model_oof_scores.items()},
        )
    qids, ndcg_arr, recall_arr = per_query_scores(
        rankings, relevant, k_ndcg=k_ndcg, k_recall=k_recall, positive_only=True
    )
    req_info_user = {
        str(row["request_id"]): int(row["user_id"])
        for row in positive_requests.select(["request_id", "user_id"]).iter_rows(named=True)
    }
    pq = pl.DataFrame(
        {
            "request_id": qids,
            "user_id": [req_info_user[q] for q in qids],
            "ndcg": ndcg_arr,
            "recall": recall_arr,
        }
    )
    pq.write_parquet(out_dir / "per_query.parquet")

    comparison = None
    baseline_id = exp.get("baseline")
    if baseline_id:
        base_pq_path = run_dir(str(baseline_id)) / "per_query.parquet"
        if base_pq_path.exists():
            base_pq = pl.read_parquet(base_pq_path).select(
                ["request_id", pl.col("ndcg").alias("b_ndcg"), pl.col("recall").alias("b_recall")]
            )
            joined = pq.join(base_pq, on="request_id", how="inner").sort("request_id")
            n_samples = int(val_cfg.get("bootstrap_samples", 2000))
            bseed = int(val_cfg.get("bootstrap_seed", 42))
            comparison = {
                "baseline_id": str(baseline_id),
                "n_common": int(joined.height),
                "ndcg": paired_bootstrap_ci(
                    joined["ndcg"].to_numpy(),
                    joined["b_ndcg"].to_numpy(),
                    n_samples=n_samples,
                    seed=bseed,
                ),
                "recall": paired_bootstrap_ci(
                    joined["recall"].to_numpy(),
                    joined["b_recall"].to_numpy(),
                    n_samples=n_samples,
                    seed=bseed,
                ),
            }

    importance = []
    if model_gains_sum:
        names = list(model_oof_scores.keys())
        blend_weights = ranker_cfg.get("blend", {}).get("weights")
        if not blend_weights or len(blend_weights) != len(names):
            blend_weights = [1.0] * len(names)
        total_gain = np.zeros(len(feature_cols), dtype=np.float64)
        total_weight = 0.0
        for name, weight in zip(names, blend_weights):
            if name not in model_gains_sum or model_gains_count.get(name, 0) <= 0:
                continue
            avg_gain = model_gains_sum[name] / float(model_gains_count[name])
            total_gain += float(weight) * avg_gain
            total_weight += float(weight)
        if total_weight > 0:
            total_gain /= total_weight
            importance = sorted(
                [(fname, float(g)) for fname, g in zip(feature_cols, total_gain)],
                key=lambda kv: kv[1],
                reverse=True,
            )

    results = {
        "experiment_id": exp_id,
        "hypothesis": exp.get("hypothesis"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "validation_cutoff_hours": cutoff_hours,
        "pool_source": exp.get("baseline"),
        "ranker": dict(ranker_cfg),
        "features": feature_cols,
        "dataset_rows": int(pool.height),
        "split": {
            "n_requests": int(split.n_requests),
            "n_positive_requests": int(split.n_positive_requests),
            "n_targets": int(split.n_targets),
        },
        "metrics": {
            "ndcg_at_10_mean_positive": float(metrics["ndcg_at_k_mean_positive"]),
            "ndcg_at_10_mean_all": float(metrics["ndcg_at_k_mean_all"]),
            "recall_at_100_mean_positive": float(metrics["recall_at_k_mean_positive"]),
            "recall_at_100_mean_all": float(metrics["recall_at_k_mean_all"]),
            "hit_at_10_positive": float(hit10),
        },
        "model_metrics": model_metrics,
        "constraints": constraints,
        "comparison": comparison,
        "feature_importance": importance[:20],
        "elapsed_s": float(time.time() - t0),
    }
    (out_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(results["metrics"], ensure_ascii=False, indent=2), flush=True)
    if comparison:
        print("vs baseline:", comparison["ndcg"], comparison["recall"], flush=True)

    if not args.no_update:
        readme_path = Path(args.config).resolve().parent / "README.md"
        if readme_path.exists():
            text = readme_path.read_text(encoding="utf-8")
            text = replace_results_block(text, _results_block(results))
            updates: dict = {
                "status": "done",
                "val_ndcg": round(results["metrics"]["ndcg_at_10_mean_positive"], 6),
                "recall_at_100": round(results["metrics"]["recall_at_100_mean_positive"], 6),
            }
            if comparison:
                nd = comparison["ndcg"]
                rc = comparison["recall"]
                updates["delta"] = round(nd["mean_diff"], 6)
                updates["delta_ci95"] = [round(nd["ci_low"], 6), round(nd["ci_high"], 6)]
                accepted = (
                    constraints["violations"] == 0
                    and nd["mean_diff"] > 0
                    and nd["ci_low"] > 0
                    and rc["mean_diff"] >= -1e-9
                )
                rejected = nd["ci_high"] <= 0
                updates["decision"] = (
                    "accepted" if accepted else ("rejected" if rejected else "inconclusive")
                )
            text = update_frontmatter(text, updates)
            readme_path.write_text(text, encoding="utf-8")
        update_hypotheses_file(
            ROOT / "HYPOTHESES.md", ROOT / "HYPOTHESES.md", ROOT / "configs", check=False
        )

    print(f"Готово за {time.time() - t0:.1f}с; результаты: {out_dir}", flush=True)
    return 0 if constraints["violations"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
