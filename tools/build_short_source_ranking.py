#!/usr/bin/env python3
"""Собрать top-K short24 RRF-кандидатов (exp + i2i) для инференса/валидации."""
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

from avito_i2i.candidates.expansion import build_history_expansion_table, table_to_rankings  # noqa: E402
from avito_i2i.candidates.i2i import select_top_by_i2i  # noqa: E402
from avito_i2i.core.paths import data_file  # noqa: E402
from avito_i2i.data.loaders import (  # noqa: E402
    load_catalog,
    load_first_message_pairs,
    load_requests,
)
from avito_i2i.ranking import messaged_to_dict  # noqa: E402
from avito_i2i.snapshots import build_i2i_graph_weighted  # noqa: E402
from avito_i2i.validation.splits import US_PER_HOUR  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--requests", default="requests.parquet")
    p.add_argument("--catalog", default="catalog.parquet")
    p.add_argument("--history", default="history.parquet")
    p.add_argument("--cutoff-hours", type=float, default=0.0)
    p.add_argument("--window-hours", type=float, default=24.0)
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument("--exp-weight", type=float, default=1.0)
    p.add_argument("--i2i-weight", type=float, default=0.5)
    p.add_argument("--out", default="artifacts/cluster_upload/short24_rrf_requests_top100.npz")
    args = p.parse_args(argv)

    def resolve(value: str, data: bool = False) -> Path:
        path = Path(value).expanduser()
        if path.is_absolute():
            return path
        if data and not (ROOT / path).exists():
            return data_file(value)
        return ROOT / path

    history = resolve(args.history, data=True)
    catalog = load_catalog(resolve(args.catalog, data=True))
    req = load_requests(resolve(args.requests, data=True), catalog)
    req = req.filter(
        pl.col("anchor_microcat_id").is_not_null()
        & pl.col("anchor_region_id").is_not_null()
    ).sort("request_id")
    cutoff_us = int(args.cutoff_hours * US_PER_HOUR)
    messaged = load_first_message_pairs(history, cutoff_us=cutoff_us)
    mb = messaged_to_dict(messaged, users=req["user_id"].unique().to_list())

    exp_table, exp_info = build_history_expansion_table(
        history,
        catalog,
        req,
        messaged,
        cutoff_us=cutoff_us,
        top_k=int(args.top_k),
        history_items_per_request=20,
        snapshot_lag_hours=0,
        window_hours=float(args.window_hours),
        max_items_per_user_group=10,
        fav_boost=2.0,
        chunk_size=4096,
        graph_version="v2",
        event_weights={"view": 1.0, "favorite": 2.0, "first_text_message": 4.0},
        graph_score_col="co_weight",
        older_window_weight=0.0,
    )
    exp_ranks = table_to_rankings(
        exp_table, rank_col="rank_exp", item_col="item_id", top_k=int(args.top_k)
    )
    graph = build_i2i_graph_weighted(
        history,
        catalog,
        cutoff_us,
        window_hours=float(args.window_hours),
        max_items_per_user_group=10,
        anchor_item_ids=req["anchor_item_id"].unique().to_list(),
        event_weights={"view": 1.0, "favorite": 2.0, "first_text_message": 4.0},
        older_window_weight=0.0,
    )
    i2i_ranks = select_top_by_i2i(
        req, graph, mb, top_k=int(args.top_k), score_col="co_weight"
    )
    req_ids = [str(x) for x in req["request_id"].to_list()]
    out = np.full((len(req_ids), int(args.top_k)), -1, dtype=np.int32)
    out_scores = np.zeros((len(req_ids), int(args.top_k)), dtype=np.float32)
    w_exp = float(args.exp_weight)
    w_i2i = float(args.i2i_weight)
    if w_exp <= 0 or w_i2i <= 0:
        raise SystemExit("--exp-weight и --i2i-weight должны быть > 0")
    for i, rid in enumerate(req_ids):
        scores: dict[int, float] = {}
        for r, it in enumerate(exp_ranks.get(rid, []), start=1):
            it_i = int(it)
            scores[it_i] = scores.get(it_i, 0.0) + w_exp / (60.0 + r)
        for r, it in enumerate(i2i_ranks.get(rid, []), start=1):
            it_i = int(it)
            scores[it_i] = scores.get(it_i, 0.0) + w_i2i / (60.0 + r)
        ordered = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[: int(args.top_k)]
        row = [it for it, _ in ordered]
        row_scores = [sc for _, sc in ordered]
        if row:
            out[i, : len(row)] = np.asarray(row, dtype=np.int32)
            out_scores[i, : len(row_scores)] = np.asarray(row_scores, dtype=np.float32)
    out_path = resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        request_ids=np.asarray(req_ids, dtype=object),
        items=out,
        scores=out_scores,
    )
    print(
        f"[short-source] requests={len(req_ids)} exp={exp_info} "
        f"i2i_edges={graph.height} out={out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
