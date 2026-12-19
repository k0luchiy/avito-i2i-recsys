#!/usr/bin/env python3
"""Срезы валидационных метрик по офлайн-OOF скорам.

Пример:
    python tools/analyze_slices.py \
      --scores artifacts/runs/E-.../blend_scores.npy \
      --out artifacts/runs/E-.../slices.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from cluster_eval_lib import Pool, compute_per_query_metrics, summarize_metrics  # noqa: E402
from avito_i2i.validation.splits import US_PER_HOUR  # noqa: E402


def _bucket_pool_size(v: int) -> str:
    if v <= 5000:
        return "<=5k"
    if v <= 20000:
        return "5k-20k"
    if v <= 100000:
        return "20k-100k"
    return ">100k"


def _bucket_views(v: float) -> str:
    if v <= 0:
        return "0"
    if v <= 2:
        return "1-2"
    if v <= 10:
        return "3-10"
    if v <= 100:
        return "11-100"
    return ">100"


def _bucket_hist(v: float) -> str:
    if v <= 0:
        return "0"
    if v <= 2:
        return "1-2"
    if v <= 5:
        return "3-5"
    if v <= 10:
        return "6-10"
    return "11+"


def _load_scores(path: Path, key: str | None) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).astype(np.float64).reshape(-1)
    z = np.load(path, allow_pickle=True)
    if key is None:
        if "blend" in z.files:
            key = "blend"
        else:
            key = z.files[0]
    return np.asarray(z[key], dtype=np.float64).reshape(-1)


def _group_metrics(labels: list[str], ndcg: np.ndarray, recall: np.ndarray, hit10: np.ndarray) -> dict:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, lab in enumerate(labels):
        groups[lab].append(i)
    out: dict[str, dict[str, float | int]] = {}
    for lab, idx in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        ii = np.asarray(idx, dtype=np.int64)
        out[lab] = {
            "n_queries": int(ii.size),
            "share": float(ii.size / len(labels)),
            "ndcg_at_10": float(ndcg[ii].mean()),
            "recall_at_100": float(recall[ii].mean()),
            "hit_at_10": float(hit10[ii].mean()),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--key", default=None)
    parser.add_argument("--pool", default="artifacts/cluster_cache/pool_v3.parquet")
    parser.add_argument("--val-requests", default="artifacts/cluster_upload/val_requests.parquet")
    parser.add_argument("--val-targets", default="artifacts/cluster_upload/val_targets.parquet")
    parser.add_argument("--user-history", default="artifacts/cluster_upload/val_user_history.parquet")
    parser.add_argument("--catalog", default="data/catalog.parquet")
    parser.add_argument("--history", default="data/history.parquet")
    parser.add_argument("--cutoff-hours", type=float, default=-96.0)
    parser.add_argument("--total-requests", type=int, default=789287)
    parser.add_argument("--skip-coldness", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    def resolve(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else ROOT / path

    pool_path = resolve(args.pool)
    vr_path = resolve(args.val_requests)
    vt_path = resolve(args.val_targets)

    # 1) Метрики по запросам на минимальном Pool без матрицы признаков.
    t = pq.read_table(
        pool_path,
        columns=["qidx", "user_id", "item_id", "rel", "in_hist", "hist_n_events", "item_views_all", "loc_match"],
    )
    n = t.num_rows
    pool = Pool(
        qidx=t["qidx"].to_numpy(zero_copy_only=False),
        user_id=t["user_id"].to_numpy(zero_copy_only=False),
        item_id=t["item_id"].to_numpy(zero_copy_only=False),
        rel=t["rel"].to_numpy(zero_copy_only=False),
        X=np.empty((n, 0), dtype=np.float32),
        feature_cols=[],
    )
    scores = _load_scores(resolve(args.scores), args.key)
    if scores.size != n:
        raise SystemExit(f"scores={scores.size} != pool rows={n}")
    metrics = compute_per_query_metrics(pool, vt_path, vr_path, scores)
    summary = summarize_metrics(metrics)
    summary["ndcg_at_10_mean_all"] = float(
        np.asarray(metrics["ndcg"], dtype=np.float64).sum() / args.total_requests
    )
    ndcg = np.asarray(metrics["ndcg"], dtype=np.float64)
    recall = np.asarray(metrics["recall"], dtype=np.float64)
    hit10 = np.asarray(metrics["hit10"], dtype=np.float64)

    # 2) Метаданные запроса.
    vr = pl.read_parquet(vr_path)
    vt = pl.read_parquet(vt_path)
    rids = vr["request_id"].to_list()
    if len(rids) != pool.nq:
        raise SystemExit("val_requests length != nq")
    rid_to_q = {r: i for i, r in enumerate(rids)}

    # размер пула microcat+region из каталога
    catalog_counts = (
        pl.read_parquet(resolve(args.catalog), columns=["microcat_id", "region_id"])
        .group_by(["microcat_id", "region_id"])
        .len()
        .rename({"len": "pool_size_cat"})
    )
    vr_meta = (
        vr.select(["request_id", "anchor_microcat_id", "anchor_region_id", "anchor_location_id"])
        .join(
            catalog_counts,
            left_on=["anchor_microcat_id", "anchor_region_id"],
            right_on=["microcat_id", "region_id"],
            how="left",
        )
        .with_columns(pl.col("pool_size_cat").fill_null(0))
    )

    # |R_q| и наличие цели в истории пользователя
    vt_counts = vt.group_by("request_id").len().rename({"len": "n_targets"})
    uh = pl.read_parquet(resolve(args.user_history), columns=["request_id", "item_id"]).unique()
    target_hist = (
        vt.select(["request_id", "target_item_id"])
        .unique()
        .join(
            uh.rename({"item_id": "target_item_id"}),
            on=["request_id", "target_item_id"],
            how="inner",
        )
        .select("request_id")
        .unique()
        .with_columns(pl.lit(True).alias("has_target_in_history"))
    )
    # location_id цели из каталога
    cat_loc = pl.read_parquet(
        resolve(args.catalog), columns=["item_id", "location_id"]
    ).rename({"item_id": "target_item_id", "location_id": "target_location_id"})
    target_loc = (
        vt.select(["request_id", "target_item_id"])
        .join(
            vr.select(["request_id", "anchor_location_id"]),
            on="request_id",
            how="left",
        )
        .join(cat_loc, on="target_item_id", how="left")
        .with_columns((pl.col("target_location_id") == pl.col("anchor_location_id")).alias("loc_match_target"))
        .group_by("request_id")
        .agg(pl.col("loc_match_target").any().alias("has_target_same_location"))
    )
    meta = (
        vr_meta.join(vt_counts, on="request_id", how="left")
        .join(target_hist, on="request_id", how="left")
        .join(target_loc, on="request_id", how="left")
        .with_columns(
            pl.col("n_targets").fill_null(0),
            pl.col("has_target_in_history").fill_null(False),
            pl.col("has_target_same_location").fill_null(False),
        )
    )
    qmap = pl.DataFrame({"request_id": rids, "qidx": list(range(len(rids)))})
    meta = meta.join(qmap, on="request_id", how="inner").sort("qidx")
    if meta.height != pool.nq:
        raise SystemExit(f"meta rows {meta.height} != nq {pool.nq}")

    # 3) Признаки запроса/топа из пула.
    first_orig = pool.order_q[pool.starts]
    hist_len = t["hist_n_events"].to_numpy(zero_copy_only=False)[first_orig]
    in_hist_arr = t["in_hist"].to_numpy(zero_copy_only=False)
    views_arr = t["item_views_all"].to_numpy(zero_copy_only=False)
    loc_arr = t["loc_match"].to_numpy(zero_copy_only=False)

    top1_orig = np.zeros(pool.nq, dtype=np.int64)
    valid_top1 = np.zeros(pool.nq, dtype=bool)
    top10_any_in_hist = np.zeros(pool.nq, dtype=bool)
    sc_s = scores[pool.order_q]
    for qi in range(pool.nq):
        s, e = int(pool.starts[qi]), int(pool.ends[qi])
        if e <= s:
            continue
        ord_local = np.lexsort((pool.item_s[s:e], -sc_s[s:e]))
        top_orig = pool.order_q[s + ord_local[:10]]
        if len(top_orig) == 0:
            continue
        valid_top1[qi] = True
        top1_orig[qi] = top_orig[0]
        top10_any_in_hist[qi] = bool(in_hist_arr[top_orig].any())
    top1_in_hist = np.zeros(pool.nq, dtype=bool)
    top1_loc_match = np.zeros(pool.nq, dtype=bool)
    top1_views = np.zeros(pool.nq, dtype=np.float64)
    if valid_top1.any():
        idx_v = top1_orig[valid_top1]
        top1_in_hist[valid_top1] = in_hist_arr[idx_v].astype(bool)
        top1_loc_match[valid_top1] = loc_arr[idx_v].astype(bool)
        top1_views[valid_top1] = views_arr[idx_v].astype(np.float64)

    # 4) Холодность целей (число view до cutoff).
    target_views_min = None
    if not args.skip_coldness:
        cutoff_us = int(args.cutoff_hours * US_PER_HOUR)
        item_views = (
            pl.scan_parquet(resolve(args.history))
            .filter(
                (pl.col("event_type") == "view")
                & (pl.col("event_time_offset_us") <= cutoff_us)
            )
            .group_by("item_id")
            .len()
            .rename({"len": "views_before"})
            .collect()
        )
        tv = (
            vt.select(["request_id", "target_item_id"])
            .join(item_views, left_on="target_item_id", right_on="item_id", how="left")
            .with_columns(pl.col("views_before").fill_null(0))
            .group_by("request_id")
            .agg(pl.col("views_before").min().alias("target_views_min"))
        )
        tv_map = dict(zip(tv["request_id"].to_list(), tv["target_views_min"].to_list()))
        target_views_min = np.asarray(
            [float(tv_map.get(r, 0.0)) for r in rids], dtype=np.float64
        )

    # 5) Группы срезов.
    labels: dict[str, list[str]] = {}
    labels["pool_size"] = [_bucket_pool_size(int(v)) for v in meta["pool_size_cat"].to_list()]
    labels["n_targets"] = ["1" if int(v) == 1 else "2+" for v in meta["n_targets"].to_list()]
    labels["history_len"] = [_bucket_hist(float(v)) for v in hist_len]
    labels["target_in_history"] = [
        "yes" if bool(v) else "no" for v in meta["has_target_in_history"].to_list()
    ]
    labels["target_same_location"] = [
        "yes" if bool(v) else "no" for v in meta["has_target_same_location"].to_list()
    ]
    labels["top1_in_history"] = ["yes" if v else "no" for v in top1_in_hist.tolist()]
    labels["top10_any_in_history"] = ["yes" if v else "no" for v in top10_any_in_hist.tolist()]
    labels["top1_loc_match"] = ["yes" if v else "no" for v in top1_loc_match.tolist()]
    labels["top1_views"] = [_bucket_views(float(v)) for v in top1_views]
    if target_views_min is not None:
        labels["target_views_min"] = [_bucket_views(float(v)) for v in target_views_min]
    labels["microcat_id"] = [str(v) for v in meta["anchor_microcat_id"].to_list()]
    labels["region_id"] = [str(v) for v in meta["anchor_region_id"].to_list()]

    slices = {
        name: _group_metrics(vals, ndcg, recall, hit10) for name, vals in labels.items()
    }
    out = {
        "scores": str(args.scores),
        "key": args.key,
        "overall": summary,
        "slices": slices,
    }
    out_path = resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"overall: {summary}")
    for name in [
        "pool_size",
        "n_targets",
        "history_len",
        "target_in_history",
        "target_same_location",
        "top1_in_history",
        "top10_any_in_history",
        "top1_loc_match",
        "top1_views",
        "target_views_min",
    ]:
        if name not in slices:
            continue
        print(f"\n== {name} ==")
        for lab, m in slices[name].items():
            print(
                f"  {lab:>10}: n={m['n_queries']:5d} NDCG={m['ndcg_at_10']:.4f} "
                f"hit@10={m['hit_at_10']:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
