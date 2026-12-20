#!/usr/bin/env python3
"""H-044: зонд retrieval-источника по всему логу (архивные items + messaged seeds).

Строит seed-таблицу пользователя (view/favorite/first_text_message, включая
архивные seed-item), граф по всему логу (опционально directed/forward с
затуханием) и оценивает top-100 кандидаторов по NDCG@10/Recall@100, покрытию
и числу новых пар «запрос–цель» вне пула H-040.

Пример:
  python tools/probe_new_retrieval.py --config configs/E-20261219-archive-msg-retrieval/config.py
"""
from __future__ import annotations

import argparse
import json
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
from avito_i2i.data.loaders import load_first_message_pairs  # noqa: E402
from avito_i2i.snapshots.raw_graph import build_raw_history_graph  # noqa: E402
from avito_i2i.validation.metrics import evaluate_queries  # noqa: E402
from avito_i2i.validation.splits import US_PER_HOUR  # noqa: E402


def _build_seed_table(
    history_path: Path,
    requests: pl.DataFrame,
    *,
    history_items_per_request: int,
    fav_boost: float,
    msg_boost: float,
    recency_weight: float,
    count_weight: float,
    anchor_seed_weight: float = 1.0,
) -> pl.DataFrame:
    users = requests["user_id"].unique().to_list()
    max_t = int(requests["anchor_view_offset_us"].max())
    events = (
        pl.scan_parquet(history_path)
        .filter(
            pl.col("user_id").is_in(users)
            & (pl.col("event_time_offset_us") <= max_t)
            & pl.col("event_type").is_in(["view", "favorite", "first_text_message"])
        )
        .select(
            [
                "user_id",
                "item_id",
                "event_type",
                "event_time_offset_us",
                "microcat_id",
                "region_id",
            ]
        )
        .collect()
    )
    req_meta = requests.select(
        [
            "request_id",
            "user_id",
            "anchor_item_id",
            "anchor_view_offset_us",
            "anchor_microcat_id",
            "anchor_region_id",
        ]
    )
    joined = events.join(req_meta, on="user_id", how="inner").filter(
        (pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us"))
        & (pl.col("microcat_id") == pl.col("anchor_microcat_id"))
        & (pl.col("region_id") == pl.col("anchor_region_id"))
        & (pl.col("item_id") != pl.col("anchor_item_id"))
    )
    agg = joined.group_by(["request_id", "item_id", "anchor_view_offset_us"]).agg(
        [
            pl.len().alias("n_events"),
            (pl.col("event_type") == "favorite").sum().alias("n_fav"),
            (pl.col("event_type") == "first_text_message").sum().alias("n_msg"),
            pl.col("event_time_offset_us").max().alias("last_t"),
        ]
    )
    scored = agg.with_columns(
        (
            recency_weight
            / (1.0 + (pl.col("anchor_view_offset_us") - pl.col("last_t")) / 3.6e9)
            + fav_boost * (pl.col("n_fav") > 0).cast(pl.Float64)
            + msg_boost * (pl.col("n_msg") > 0).cast(pl.Float64)
            + count_weight * pl.col("n_events").cast(pl.Float64).log1p()
        ).alias("hw")
    ).sort(["request_id", "hw", "item_id"], descending=[False, True, False])
    scored = scored.with_columns(
        pl.col("item_id").cum_count().over("request_id").alias("_rk")
    ).filter(pl.col("_rk") <= history_items_per_request)
    seeds = scored.select(["request_id", pl.col("item_id").alias("seed_item_id"), "hw"])

    # Anchor как отдельный seed (с весом anchor_seed_weight).
    anchor_seeds = requests.select(
        [
            "request_id",
            pl.col("anchor_item_id").alias("seed_item_id"),
            pl.lit(float(anchor_seed_weight)).alias("hw"),
        ]
    )
    return pl.concat([seeds, anchor_seeds], how="vertical")


def _rankings_from_table(table: pl.DataFrame, request_ids: list[str]) -> dict[str, list[int]]:
    grouped = (
        table.sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .group_by("request_id", maintain_order=True)
        .agg(pl.col("item_id").implode().alias("items"))
    )
    mp = {str(r["request_id"]): [int(x) for x in r["items"]] for r in grouped.iter_rows(named=True)}
    return {rid: mp.get(rid, []) for rid in request_ids}


def _to_npz(
    path: Path,
    request_ids: list[str],
    rankings: dict[str, list[int]],
    top_k: int,
) -> None:
    out = np.full((len(request_ids), top_k), -1, dtype=np.int32)
    for i, rid in enumerate(request_ids):
        row = rankings.get(rid, [])[:top_k]
        if row:
            out[i, : len(row)] = np.asarray(row, dtype=np.int32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        request_ids=np.asarray(request_ids, dtype=object),
        items=out,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--direction", default=None, choices=["undirected", "forward"])
    parser.add_argument("--window-hours", type=float, default=None)
    parser.add_argument("--max-items-per-user-group", type=int, default=None)
    parser.add_argument("--tau-hours", type=float, default=None)
    parser.add_argument("--degree-norm", action="store_true", help="нормировать вес ребра на степени source/target")
    parser.add_argument("--degree-alpha", type=float, default=None)
    parser.add_argument("--degree-beta", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--anchor-seed-weight",
        type=float,
        default=None,
        help="вес опорного anchor как seed (по умолчанию из config.probe)",
    )
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)

    t0 = time.time()
    cfg = load_config(args.config)
    probe = dict(cfg.get("probe", {}))
    if args.direction:
        probe["direction"] = args.direction
    if args.window_hours is not None:
        probe["window_hours"] = args.window_hours
    if args.max_items_per_user_group is not None:
        probe["max_items_per_user_group"] = args.max_items_per_user_group
    if args.tau_hours is not None:
        probe["time_decay_tau_hours"] = args.tau_hours
    if args.degree_norm:
        probe["degree_norm"] = True
    if args.degree_alpha is not None:
        probe["degree_alpha"] = args.degree_alpha
    if args.degree_beta is not None:
        probe["degree_beta"] = args.degree_beta
    if args.anchor_seed_weight is not None:
        probe["anchor_seed_weight"] = args.anchor_seed_weight
    top_k = int(args.top_k or probe.get("top_k", 100))
    cutoff_hours = float(probe.get("cutoff_hours", -96))
    snapshot_lag_hours = float(probe.get("snapshot_lag_hours", 0))
    cutoff_us = int(cutoff_hours * US_PER_HOUR)
    snapshot_cutoff_us = cutoff_us - int(snapshot_lag_hours * US_PER_HOUR)

    history_path = data_file(probe.get("history_filename", "history.parquet"))
    catalog = pl.read_parquet(
        data_file(probe.get("catalog_filename", "catalog.parquet")),
        columns=["item_id", "microcat_id", "region_id"],
    )
    requests = pl.read_parquet(probe.get("val_requests", "artifacts/cluster_upload/val_requests.parquet"))
    targets = pl.read_parquet(probe.get("val_targets", "artifacts/cluster_upload/val_targets.parquet"))
    request_ids = [str(x) for x in requests["request_id"].to_list()]
    relevant = (
        targets.group_by("request_id")
        .agg(pl.col("target_item_id").implode().alias("items"))
        .rows()
    )
    relevant = {str(rid): set(int(x) for x in items) for rid, items in relevant}
    print(f"[probe] requests={len(requests)} targets={targets.height} cutoff={cutoff_hours} S_lag={snapshot_lag_hours}", flush=True)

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
        anchor_seed_weight=float(probe.get("anchor_seed_weight", 1.0)),
    )
    seed_items = seeds["seed_item_id"].unique().to_list()
    print(
        f"[probe] seeds rows={seeds.height} unique={len(seed_items)} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    direction = str(probe.get("direction", "undirected"))
    graph = build_raw_history_graph(
        history_path,
        snapshot_cutoff_us,
        window_hours=float(probe.get("window_hours", 168.0)),
        max_items_per_user_group=int(probe.get("max_items_per_user_group", 10)),
        anchor_item_ids=seed_items,
        event_weights=probe.get("event_weights"),
        older_window_weight=float(probe.get("older_window_weight", 0.5)),
        direction=direction,
        time_decay_tau_hours=probe.get("time_decay_tau_hours"),
    )
    print(
        f"[probe] graph dir={direction} edges={graph.height} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    # Expansion: seed -> candidate through graph.
    graph2 = graph.rename({"anchor_item_id": "seed_item_id", "item_id": "cand_item_id"})
    exp = seeds.join(graph2, on="seed_item_id", how="inner")
    if exp.height == 0:
        raise SystemExit("Пустая экспансия: в графе нет рёбер от seed-объявлений")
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
            (pl.col("w") / ((pl.col("src_deg") + 1.0)**alpha * (pl.col("dst_deg") + 1.0)**beta)).alias("w")
        )
    agg = exp.group_by(["request_id", "cand_item_id"]).agg(
        [
            pl.col("w").sum().alias("score"),
            pl.col("seed_item_id").n_unique().alias("exp_support"),
            pl.col("co_count").max().alias("exp_max_cnt"),
        ]
    ).rename({"cand_item_id": "item_id"})

    # Оставить только каталог, ту же группу, не anchor и не messaged.
    cand = agg.join(catalog.rename({"microcat_id": "c_mc", "region_id": "c_reg"}), on="item_id", how="inner")
    cand = cand.join(
        requests.select(
            [
                "request_id",
                "user_id",
                "anchor_item_id",
                "anchor_microcat_id",
                "anchor_region_id",
            ]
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
    # top_k per request
    cand = (
        cand.sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .with_columns(pl.col("item_id").cum_count().over("request_id").alias("rank_src"))
        .filter(pl.col("rank_src") <= top_k)
    )
    # target relevance for metrics
    cand = cand.join(
        targets.select(
            ["request_id", pl.col("target_item_id").alias("item_id"), pl.lit(1).alias("is_target")]
        ),
        on=["request_id", "item_id"],
        how="left",
    )
    rankings = _rankings_from_table(cand, request_ids)
    metrics = evaluate_queries(rankings, relevant, k_ndcg=10, k_recall=100, total_queries=len(request_ids))
    hit10 = sum(
        1 for rid in request_ids if any(it in relevant.get(rid, set()) for it in rankings.get(rid, [])[:10])
    ) / max(len(relevant), 1)
    # coverage / new pairs
    rel_hits = cand.filter(pl.col("is_target").is_not_null())
    covered_req = rel_hits["request_id"].n_unique()
    # base pool H-040 keys
    base_pool = pl.read_parquet(
        str(probe.get("baseline_pool", "artifacts/cluster_upload/h040_full117.parquet")),
        columns=["request_id", "item_id"],
    )
    source_top = cand.select(["request_id", "item_id"])
    new_cand = source_top.join(
        base_pool.with_columns(pl.lit(1).alias("_in_base")),
        on=["request_id", "item_id"],
        how="left",
    ).filter(pl.col("_in_base").is_null())
    new_pairs = rel_hits.select(["request_id", "item_id"]).join(
        base_pool.with_columns(pl.lit(1).alias("_in_base")),
        on=["request_id", "item_id"],
        how="left",
    ).filter(pl.col("_in_base").is_null())
    all_target_pairs = targets.height
    # recall of candidate source top100 vs all target pairs
    summary = {
        "experiment_id": cfg.get("experiment", {}).get("id"),
        "probe": {
            **{k: v for k, v in probe.items() if k != "event_weights"},
            "event_weights": probe.get("event_weights"),
            "direction": direction,
            "top_k": top_k,
        },
        "source_metrics": {
            "ndcg_at_10_mean_positive": float(metrics["ndcg_at_k_mean_positive"]),
            "recall_at_100_mean_positive": float(metrics["recall_at_k_mean_positive"]),
            "hit_at_10_positive": float(hit10),
        },
        "covered_requests": int(covered_req),
        "covered_request_frac": float(covered_req / max(len(relevant), 1)),
        "target_pairs_found_top100": int(rel_hits.height),
        "target_pairs_total": int(all_target_pairs),
        "pair_recall_top100": float(rel_hits.height / max(all_target_pairs, 1)),
        "new_target_pairs_outside_h040": int(new_pairs.height),
        "new_candidates_outside_h040": int(new_cand.height),
        "candidate_rows_top100": int(cand.height),
        "graph_edges": int(graph.height),
        "elapsed_s": float(time.time() - t0),
    }
    out_dir = Path(args.out_dir or probe.get("out_dir", f"artifacts/runs/{cfg.get('experiment', {}).get('id', 'probe')}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{direction}"
    if probe.get("time_decay_tau_hours"):
        tag += f"_tau{probe['time_decay_tau_hours']}"
    if probe.get("degree_norm"):
        tag += "_degnorm"
    (out_dir / f"probe_{tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if bool(probe.get("save_npz", False)):
        _to_npz(out_dir / f"candidates_{tag}_top{top_k}.npz", request_ids, rankings, top_k)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
