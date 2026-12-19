#!/usr/bin/env python3
"""Собрать top-K recent-popularity кандидатов для запросов (npz request_ids/items)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from avito_i2i.ranking import group_top_to_lists, messaged_to_dict, select_top_by_group_popularity  # noqa: E402
from avito_i2i.snapshots import build_group_top_items  # noqa: E402
from avito_i2i.validation.splits import US_PER_HOUR  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", default="data/history.parquet")
    parser.add_argument("--catalog", default="data/catalog.parquet")
    parser.add_argument("--requests", default="artifacts/cluster_upload/val_requests.parquet")
    parser.add_argument("--messaged", default="artifacts/cluster_upload/val_messaged.parquet")
    parser.add_argument("--cutoff-hours", type=float, default=-96.0)
    parser.add_argument("--lag-hours", type=float, default=6.0)
    parser.add_argument("--window-hours", type=float, default=24.0)
    parser.add_argument("--top-n-per-group", type=int, default=1000)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument(
        "--event-types",
        default="view",
        help="типы событий через запятую (view,favorite,first_text_message)",
    )
    parser.add_argument(
        "--event-weights",
        default="",
        help="веса событий через запятую, например view=1,favorite=2,first_text_message=4; пусто — считать события",
    )
    parser.add_argument(
        "--group-keys",
        default="microcat_id,region_id",
        help="ключи групп через запятую (microcat_id,region_id[,location_id])",
    )
    parser.add_argument("--out", default="artifacts/cluster_upload/recent_pop24_top50.npz")
    args = parser.parse_args(argv)

    def resolve(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else ROOT / path

    history = resolve(args.history)
    catalog = pl.read_parquet(resolve(args.catalog))
    vr = pl.read_parquet(resolve(args.requests))
    messaged = pl.read_parquet(resolve(args.messaged))
    mb = messaged_to_dict(messaged, users=vr["user_id"].unique().to_list())
    snapshot_us = int(args.cutoff_hours * US_PER_HOUR) - int(args.lag_hours * US_PER_HOUR)
    start_us = snapshot_us - int(args.window_hours * US_PER_HOUR)
    event_types = [x.strip() for x in args.event_types.split(",") if x.strip()]
    if not event_types:
        raise SystemExit("--event-types пуст")
    filter_expr = (
        pl.col("event_type").is_in(event_types)
        & (pl.col("event_time_offset_us") > start_us)
        & (pl.col("event_time_offset_us") <= snapshot_us)
    )
    weights: dict[str, float] = {}
    if args.event_weights.strip():
        for part in args.event_weights.split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                weights[k.strip()] = float(v)
        missing = [et for et in event_types if et not in weights]
        if missing:
            raise SystemExit(f"--event-weights не задаёт веса для {missing}")
        weight_expr = pl.when(pl.col("event_type") == event_types[0]).then(
            pl.lit(weights[event_types[0]])
        )
        for et in event_types[1:]:
            weight_expr = weight_expr.when(pl.col("event_type") == et).then(
                pl.lit(weights[et])
            )
        weight_expr = weight_expr.otherwise(0.0)
        counts = (
            pl.scan_parquet(history)
            .filter(filter_expr)
            .select(["item_id", weight_expr.alias("w")])
            .group_by("item_id")
            .agg(pl.col("w").sum().round().cast(pl.Int64).alias("popularity"))
            .filter(pl.col("popularity") > 0)
            .collect(engine="streaming")
        )
    else:
        counts = (
            pl.scan_parquet(history)
            .filter(filter_expr)
            .select(["item_id"])
            .group_by("item_id")
            .len()
            .rename({"len": "popularity"})
            .collect(engine="streaming")
        )
    group_keys = [x.strip() for x in args.group_keys.split(",") if x.strip()]
    key_cols = [f"anchor_{k}" for k in group_keys]
    top = build_group_top_items(
        catalog,
        counts,
        top_n_per_group=int(args.top_n_per_group),
        group_keys=group_keys,
    )
    lists = group_top_to_lists(top, group_keys=group_keys)
    rankings = select_top_by_group_popularity(
        vr,
        lists,
        mb,
        top_k=int(args.top_k),
        key_cols=key_cols,
    )
    rids = [str(x) for x in vr["request_id"].to_list()]
    k = int(args.top_k)
    items = np.full((len(rids), k), -1, dtype=np.int32)
    n_short = 0
    for i, rid in enumerate(rids):
        row = rankings.get(rid, [])
        if len(row) < k:
            n_short += 1
        row = row[:k]
        if row:
            items[i, : len(row)] = np.asarray(row, dtype=np.int32)
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, request_ids=np.asarray(rids, dtype=object), items=items)
    print(
        f"[recent_pop] requests={len(rids)}, top_k={k}, short_queries={n_short}, "
        f"counts_rows={counts.height}, out={out} ({out.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
