"""User-history expansion: i2i-соседи недавних/избранных объявлений истории пользователя."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from avito_i2i.candidates.history import build_user_history_table
from avito_i2i.snapshots.i2i import (
    US_PER_HOUR,
    build_i2i_graph,
    build_i2i_graph_weighted,
)

_EMPTY_TABLE_SCHEMA = {
    "request_id": pl.Utf8,
    "item_id": pl.Int64,
    "exp_score": pl.Float64,
    "exp_support": pl.UInt32,
    "exp_max_cnt": pl.UInt32,
    "exp_max_co_weight": pl.Float64,
    "rank_exp": pl.UInt32,
}


def build_history_expansion_table(
    history_path: str | Path,
    catalog: pl.DataFrame,
    requests: pl.DataFrame,
    messaged_pairs: pl.DataFrame,
    *,
    cutoff_us: int,
    top_k: int = 100,
    history_items_per_request: int = 20,
    snapshot_lag_hours: float = 6.0,
    window_hours: float = 168.0,
    max_items_per_user_group: int = 10,
    fav_boost: float = 2.0,
    chunk_size: int = 4096,
    graph_version: str = "v1",
    event_weights: dict[str, float] | None = None,
    graph_score_col: str = "co_count",
    older_window_weight: float = 0.0,
    snapshot_cutoff_us: int | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Таблица top-k кандидатов history expansion с признаками скора.

    Колонки результата: request_id, item_id, exp_score, exp_support, exp_max_cnt,
    rank_exp (1..top_k внутри запроса).
    """
    if requests.height == 0:
        return pl.DataFrame(schema=_EMPTY_TABLE_SCHEMA), {
            "requests_with_candidates": 0,
            "expanded_pairs": 0,
        }

    hist = build_user_history_table(history_path, catalog, requests, messaged_pairs)
    if hist.height == 0:
        return pl.DataFrame(schema=_EMPTY_TABLE_SCHEMA), {
            "requests_with_candidates": 0,
            "expanded_pairs": 0,
        }

    hist = (
        hist.sort(["request_id", "age_h", "item_id"])
        .with_columns(pl.col("item_id").cum_count().over("request_id").alias("_hrk"))
        .filter(pl.col("_hrk") <= history_items_per_request)
        .with_columns(
            (
                1.0 / (1.0 + pl.col("age_h"))
                + fav_boost * (pl.col("n_fav") > 0).cast(pl.Float64)
            ).alias("hw")
        )
        .drop("_hrk")
    )

    if snapshot_cutoff_us is None:
        snapshot_cutoff_us = int(cutoff_us - snapshot_lag_hours * US_PER_HOUR)
    history_items = hist["item_id"].unique().to_list()
    if graph_version == "v2":
        graph = build_i2i_graph_weighted(
            history_path,
            catalog,
            snapshot_cutoff_us,
            window_hours=window_hours,
            max_items_per_user_group=max_items_per_user_group,
            anchor_item_ids=history_items,
            event_weights=event_weights,
            older_window_weight=older_window_weight,
        )
    else:
        graph = build_i2i_graph(
            history_path,
            catalog,
            snapshot_cutoff_us,
            window_hours=window_hours,
            max_items_per_user_group=max_items_per_user_group,
            anchor_item_ids=history_items,
        )
    if graph.height == 0:
        return pl.DataFrame(schema=_EMPTY_TABLE_SCHEMA), {
            "requests_with_candidates": 0,
            "expanded_pairs": 0,
            "graph_edges": 0,
        }
    edge_col = graph_score_col if graph_score_col in graph.columns else "co_count"
    graph = graph.rename({"anchor_item_id": "hist_item_id", "item_id": "cand_item_id"})

    req_meta = requests.select(["request_id", "user_id", "anchor_item_id"])
    msg = messaged_pairs.filter(
        pl.col("user_id").is_in(requests["user_id"].unique().to_list())
    ).select(["user_id", "item_id"])
    tables: list[pl.DataFrame] = []
    expanded_pairs = 0
    rids = hist["request_id"].unique(maintain_order=True).to_list()

    for i in range(0, len(rids), chunk_size):
        chunk_rids = rids[i : i + chunk_size]
        h_chunk = hist.filter(pl.col("request_id").is_in(chunk_rids))
        exp = h_chunk.select(["request_id", "item_id", "hw"]).join(
            graph, left_on="item_id", right_on="hist_item_id", how="inner"
        )
        if exp.height == 0:
            continue
        expanded_pairs += int(exp.height)
        exp = exp.with_columns(
            (pl.col("hw") * pl.col(edge_col).cast(pl.Float64).log1p()).alias("w")
        )
        has_co_weight = "co_weight" in exp.columns
        agg_exprs = [
            pl.col("w").sum().alias("exp_score"),
            pl.len().alias("exp_support"),
            pl.col("co_count").max().alias("exp_max_cnt"),
        ]
        if has_co_weight:
            agg_exprs.append(pl.col("co_weight").max().alias("exp_max_co_weight"))
        agg = exp.group_by(["request_id", "cand_item_id"]).agg(agg_exprs)
        if not has_co_weight:
            agg = agg.with_columns(pl.lit(0.0).alias("exp_max_co_weight"))
        req_chunk = req_meta.filter(pl.col("request_id").is_in(chunk_rids))
        agg = agg.join(req_chunk, on="request_id", how="inner")
        agg = agg.filter(pl.col("cand_item_id") != pl.col("anchor_item_id"))
        if msg.height > 0:
            msg2 = msg.rename({"item_id": "cand_item_id"}).with_columns(
                pl.lit(1).alias("_is_msg")
            )
            agg = agg.join(msg2, on=["user_id", "cand_item_id"], how="left").filter(
                pl.col("_is_msg").is_null()
            ).drop("_is_msg")
        top = (
            agg.sort(
                ["request_id", "exp_score", "cand_item_id"],
                descending=[False, True, False],
            )
            .with_columns(
                pl.col("cand_item_id").cum_count().over("request_id").alias("rank_exp")
            )
            .filter(pl.col("rank_exp") <= top_k)
            .select(
                [
                    "request_id",
                    pl.col("cand_item_id").alias("item_id"),
                    "exp_score",
                    "exp_support",
                    "exp_max_cnt",
                    "exp_max_co_weight",
                    "rank_exp",
                ]
            )
        )
        tables.append(top)

    info = {
        "expanded_pairs": expanded_pairs,
        "graph_edges": int(graph.height),
        "history_items": int(len(history_items)),
    }
    if not tables:
        info["requests_with_candidates"] = 0
        return pl.DataFrame(schema=_EMPTY_TABLE_SCHEMA), info
    table = pl.concat(tables).sort(["request_id", "rank_exp"])
    info["requests_with_candidates"] = int(table["request_id"].n_unique())
    return table, info


def table_to_rankings(
    table: pl.DataFrame,
    *,
    rank_col: str = "rank_exp",
    item_col: str = "item_id",
    top_k: int = 100,
) -> dict[str, list[int]]:
    if table.height == 0:
        return {}
    top = table.filter(pl.col(rank_col) <= top_k).sort(["request_id", rank_col])
    result: dict[str, list[int]] = {}
    for rid, items in (
        top.group_by("request_id", maintain_order=True)
        .agg(pl.col(item_col).implode().alias("items"))
        .iter_rows()
    ):
        result[str(rid)] = [int(x) for x in items]
    return result


def build_history_expansion_candidates(
    history_path: str | Path,
    catalog: pl.DataFrame,
    requests: pl.DataFrame,
    messaged_pairs: pl.DataFrame,
    *,
    cutoff_us: int,
    top_k: int = 100,
    history_items_per_request: int = 20,
    snapshot_lag_hours: float = 6.0,
    window_hours: float = 168.0,
    max_items_per_user_group: int = 10,
    fav_boost: float = 2.0,
    chunk_size: int = 4096,
    graph_version: str = "v1",
    event_weights: dict[str, float] | None = None,
    graph_score_col: str = "co_count",
    older_window_weight: float = 0.0,
    snapshot_cutoff_us: int | None = None,
) -> tuple[dict[str, list[int]], dict]:
    """Кандидаты — top-k соседей истории (см. build_history_expansion_table)."""
    table, info = build_history_expansion_table(
        history_path,
        catalog,
        requests,
        messaged_pairs,
        cutoff_us=cutoff_us,
        top_k=top_k,
        history_items_per_request=history_items_per_request,
        snapshot_lag_hours=snapshot_lag_hours,
        window_hours=window_hours,
        max_items_per_user_group=max_items_per_user_group,
        fav_boost=fav_boost,
        chunk_size=chunk_size,
        graph_version=graph_version,
        event_weights=event_weights,
        graph_score_col=graph_score_col,
        older_window_weight=older_window_weight,
        snapshot_cutoff_us=snapshot_cutoff_us,
    )
    rankings = table_to_rankings(table, rank_col="rank_exp", item_col="item_id", top_k=top_k)
    return rankings, info
