#!/usr/bin/env python3
"""Собрать top-K кандидатов archive_msg_seed_expansion для произвольных запросов.

Используется для тестового инференса (S=0) и воспроизведения источника H-044:
seed-таблица (view/favorite/first_text_message до anchor_view_offset_us, включая
архивные items) -> expansion по raw-графу всего лога -> фильтры каталога/группы/
anchor/messaged. Возвращает npz (request_ids, items) для extra_ranking.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from avito_i2i.core.config import load_config  # noqa: E402
from avito_i2i.core.paths import data_file  # noqa: E402
from avito_i2i.data.loaders import load_catalog, load_first_message_pairs, load_requests  # noqa: E402
from avito_i2i.snapshots.raw_graph import build_raw_history_graph  # noqa: E402
from avito_i2i.validation.splits import US_PER_HOUR  # noqa: E402
from probe_new_retrieval import _build_seed_table  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--requests", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--cutoff-hours", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--anchor-seed-weight", type=float, default=None)
    args = parser.parse_args(argv)

    t0 = time.time()
    cfg = load_config(args.config)
    probe = dict(cfg.get("probe", {}))
    history_path = data_file(probe.get("history_filename", "history.parquet"))
    catalog = load_catalog(data_file(probe.get("catalog_filename", "catalog.parquet")))
    requests_path = args.requests or probe.get("requests", "requests.parquet")
    req_p = Path(str(requests_path)).expanduser()
    if not req_p.is_absolute():
        if (ROOT / req_p).exists():
            req_p = ROOT / req_p
        else:
            req_p = data_file(str(requests_path))
    cutoff_hours = float(args.cutoff_hours if args.cutoff_hours is not None else probe.get("cutoff_hours", -96))
    cutoff_us = int(cutoff_hours * US_PER_HOUR)
    lag = float(probe.get("snapshot_lag_hours", 0))
    snapshot_cutoff_us = cutoff_us - int(lag * US_PER_HOUR)
    top_k = int(args.top_k or probe.get("top_k", 100))

    requests = load_requests(req_p, catalog).filter(
        pl.col("anchor_microcat_id").is_not_null()
        & pl.col("anchor_region_id").is_not_null()
    ).sort("request_id")
    request_ids = [str(x) for x in requests["request_id"].to_list()]
    print(f"[archive-src] requests={len(requests)} cutoff={cutoff_hours} S_lag={lag} top_k={top_k}", flush=True)

    messaged = load_first_message_pairs(history_path, cutoff_us=cutoff_us)
    users = requests["user_id"].unique().to_list()
    messaged_req = messaged.filter(pl.col("user_id").is_in(users))

    seeds = _build_seed_table(
        history_path,
        requests,
        history_items_per_request=int(probe.get("history_items_per_request", 20)),
        fav_boost=float(probe.get("fav_boost", 2.0)),
        msg_boost=float(probe.get("msg_boost", 4.0)),
        recency_weight=float(probe.get("recency_weight", 3.0)),
        count_weight=float(probe.get("count_weight", 1.0)),
        anchor_seed_weight=float(
            args.anchor_seed_weight
            if args.anchor_seed_weight is not None
            else probe.get("anchor_seed_weight", 1.0)
        ),
    )
    seed_items = seeds["seed_item_id"].unique().to_list()
    print(f"[archive-src] seeds={seeds.height} unique={len(seed_items)} ({time.time() - t0:.1f}s)", flush=True)

    graph = build_raw_history_graph(
        history_path,
        snapshot_cutoff_us,
        window_hours=float(probe.get("window_hours", 168.0)),
        max_items_per_user_group=int(probe.get("max_items_per_user_group", 10)),
        anchor_item_ids=seed_items,
        event_weights=probe.get("event_weights"),
        older_window_weight=float(probe.get("older_window_weight", 0.5)),
        direction=str(probe.get("direction", "undirected")),
        time_decay_tau_hours=probe.get("time_decay_tau_hours"),
    )
    print(f"[archive-src] graph edges={graph.height} ({time.time() - t0:.1f}s)", flush=True)

    graph2 = graph.rename({"anchor_item_id": "seed_item_id", "item_id": "cand_item_id"})
    exp = seeds.join(graph2, on="seed_item_id", how="inner")
    weight_mode = str(probe.get("weight_mode", "log1p"))
    if weight_mode == "linear":
        w_expr = pl.col("hw") * pl.col("co_weight")
    elif weight_mode == "count":
        w_expr = pl.col("hw") * pl.col("co_count").cast(pl.Float64)
    else:
        w_expr = pl.col("hw") * pl.col("co_weight").log1p()
    exp = exp.with_columns(w_expr.alias("w"))
    if bool(probe.get("degree_norm", False)):
        src_deg = graph2.group_by("seed_item_id").agg(pl.col("co_weight").sum().alias("src_deg"))
        dst_deg = graph2.group_by("cand_item_id").agg(pl.col("co_weight").sum().alias("dst_deg"))
        exp = exp.join(src_deg, on="seed_item_id", how="left").join(dst_deg, on="cand_item_id", how="left")
        alpha = float(probe.get("degree_alpha", 0.5))
        beta = float(probe.get("degree_beta", 0.5))
        exp = exp.with_columns(
            (pl.col("w") / ((pl.col("src_deg") + 1.0) ** alpha * (pl.col("dst_deg") + 1.0) ** beta)).alias("w")
        )
    agg = exp.group_by(["request_id", "cand_item_id"]).agg(
        [
            pl.col("w").sum().alias("score"),
            pl.col("seed_item_id").n_unique().alias("exp_support"),
            pl.col("co_count").max().alias("exp_max_cnt"),
            pl.col("co_weight").max().alias("exp_max_co_weight"),
        ]
    ).rename({"cand_item_id": "item_id"})

    cand = agg.join(
        catalog.select(["item_id", "microcat_id", "region_id"]).rename(
            {"microcat_id": "c_mc", "region_id": "c_reg"}
        ),
        on="item_id",
        how="inner",
    )
    cand = cand.join(
        requests.select(
            ["request_id", "user_id", "anchor_item_id", "anchor_microcat_id", "anchor_region_id"]
        ),
        on="request_id",
        how="left",
    ).filter(
        (pl.col("c_mc") == pl.col("anchor_microcat_id"))
        & (pl.col("c_reg") == pl.col("anchor_region_id"))
        & (pl.col("item_id") != pl.col("anchor_item_id"))
    )
    if messaged_req.height > 0:
        msg_keys = messaged_req.select(["user_id", pl.col("item_id")]).unique()
        cand = cand.join(
            msg_keys.with_columns(pl.lit(1).alias("_is_msg")),
            on=["user_id", "item_id"],
            how="left",
        ).filter(pl.col("_is_msg").is_null()).drop("_is_msg")
    cand = (
        cand.sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .with_columns(pl.col("item_id").cum_count().over("request_id").alias("rank_src"))
        .filter(pl.col("rank_src") <= top_k)
    )
    grouped = cand.group_by("request_id", maintain_order=True).agg(
        [
            pl.col("item_id").implode().alias("items"),
            pl.col("score").implode().alias("scores"),
            pl.col("exp_support").implode().alias("support"),
            pl.col("exp_max_cnt").implode().alias("max_cnt"),
            pl.col("exp_max_co_weight").implode().alias("co_weight"),
        ]
    )
    mp = {
        str(r["request_id"]): (
            [int(x) for x in r["items"]],
            [float(x) for x in r["scores"]],
            [float(x) for x in r["support"]],
            [float(x) for x in r["max_cnt"]],
            [float(x) for x in r["co_weight"]],
        )
        for r in grouped.iter_rows(named=True)
    }
    out = np.full((len(request_ids), top_k), -1, dtype=np.int32)
    out_scores = np.zeros((len(request_ids), top_k), dtype=np.float32)
    out_support = np.zeros((len(request_ids), top_k), dtype=np.float32)
    out_max_cnt = np.zeros((len(request_ids), top_k), dtype=np.float32)
    out_co_weight = np.zeros((len(request_ids), top_k), dtype=np.float32)
    for i, rid in enumerate(request_ids):
        got = mp.get(rid)
        if not got:
            continue
        items, scores, support, max_cnt, co_weight = got
        n = min(len(items), top_k)
        if n <= 0:
            continue
        out[i, :n] = np.asarray(items[:n], dtype=np.int32)
        out_scores[i, :n] = np.asarray(scores[:n], dtype=np.float32)
        out_support[i, :n] = np.asarray(support[:n], dtype=np.float32)
        out_max_cnt[i, :n] = np.asarray(max_cnt[:n], dtype=np.float32)
        out_co_weight[i, :n] = np.asarray(co_weight[:n], dtype=np.float32)
    out_path = Path(args.out or probe.get("out_npz", "artifacts/cluster_upload/archive_msg_requests_top100.npz"))
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        request_ids=np.asarray(request_ids, dtype=object),
        items=out,
        scores=out_scores,
        support=out_support,
        max_cnt=out_max_cnt,
        co_weight=out_co_weight,
    )
    print(
        f"[archive-src] rows={len(request_ids)} nonempty={int((out[:, 0] != -1).sum())} "
        f"candidates={cand.height} -> {out_path} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
