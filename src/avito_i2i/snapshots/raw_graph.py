"""Co-visitation граф по всему логу, включая архивные item_id.

В отличие от `build_i2i_graph_weighted`, граф строится по `microcat_id/region_id`
из самой истории и не отбрасывает объявления, которых нет в `catalog.parquet`.
Опционально поддерживает направленные переходы «старше → новее» с временным
затуханием (сессионная/последовательная близость).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl

US_PER_HOUR = 3600 * 1_000_000


def _raw_window_edges(
    history_path: str | Path,
    start_us: int,
    end_us: int,
    max_items_per_user_group: int,
    anchors_arr: np.ndarray | None,
    weights: dict[str, float],
    *,
    direction: str = "undirected",
    time_decay_tau_hours: float | None = None,
) -> pl.DataFrame:
    schema = {
        "anchor_item_id": pl.Int32,
        "item_id": pl.Int32,
        "co_count": pl.UInt32,
        "co_weight": pl.Float64,
    }
    if anchors_arr is not None and len(anchors_arr) == 0:
        return pl.DataFrame(schema=schema)

    events = (
        pl.scan_parquet(history_path)
        .filter(
            (pl.col("event_time_offset_us") > start_us)
            & (pl.col("event_time_offset_us") <= end_us)
            & pl.col("microcat_id").is_not_null()
            & pl.col("region_id").is_not_null()
        )
        .select(
            [
                "user_id",
                "item_id",
                "microcat_id",
                "region_id",
                "event_type",
                "event_time_offset_us",
            ]
        )
        .collect()
    )
    if events.height == 0:
        return pl.DataFrame(schema=schema)

    weight_expr = None
    for event_type, weight in weights.items():
        cond = pl.col("event_type") == event_type
        weight_expr = (
            pl.when(cond).then(pl.lit(float(weight)))
            if weight_expr is None
            else weight_expr.when(cond).then(pl.lit(float(weight)))
        )
    weight_expr = weight_expr.otherwise(1.0)
    events = events.with_columns(weight_expr.alias("_ew"))

    ui = events.group_by(
        ["user_id", "microcat_id", "region_id", "item_id"]
    ).agg(
        [
            pl.col("_ew").max().alias("iw"),
            pl.col("event_time_offset_us").max().alias("last_ts"),
        ]
    )
    del events
    ui = ui.sort(["user_id", "microcat_id", "region_id", "last_ts", "item_id"])
    ug = ui.group_by(
        ["user_id", "microcat_id", "region_id"], maintain_order=True
    ).agg(
        [
            pl.col("item_id").slice(-max_items_per_user_group).alias("items"),
            pl.col("iw").slice(-max_items_per_user_group).alias("weights"),
            pl.col("last_ts").slice(-max_items_per_user_group).alias("last_ts"),
        ]
    )
    del ui
    lens = ug["items"].list.len().to_numpy()
    ug = ug.filter(lens >= 2)
    lens = lens[lens >= 2]
    if lens.size == 0:
        return pl.DataFrame(schema=schema)

    flat_i = ug["items"].explode().to_numpy().astype(np.int64)
    flat_w = ug["weights"].explode().to_numpy().astype(np.float64)
    flat_t = ug["last_ts"].explode().to_numpy().astype(np.int64)
    del ug
    starts = np.zeros(len(lens), dtype=np.int64)
    starts[1:] = np.cumsum(lens)[:-1]

    a_parts: list[np.ndarray] = []
    b_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    for n in range(2, int(lens.max()) + 1):
        mask = lens == n
        if not mask.any():
            continue
        idx = starts[mask][:, None] + np.arange(n)[None, :]
        mat_i = flat_i[idx]
        mat_w = flat_w[idx]
        mat_t = flat_t[idx]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if direction == "forward" and j <= i:
                    continue
                a = mat_i[:, i]
                b = mat_i[:, j]
                if anchors_arr is None:
                    keep = np.ones(len(a), dtype=bool)
                else:
                    pos = np.minimum(
                        np.searchsorted(anchors_arr, a), len(anchors_arr) - 1
                    )
                    keep = anchors_arr[pos] == a
                if not keep.any():
                    continue
                pair_w = mat_w[:, i] * mat_w[:, j]
                if direction == "forward" and time_decay_tau_hours:
                    dt_h = np.maximum(mat_t[:, j] - mat_t[:, i], 0) / (
                        US_PER_HOUR * float(time_decay_tau_hours)
                    )
                    pair_w = pair_w * np.exp(-dt_h)
                a_parts.append(a[keep])
                b_parts.append(b[keep])
                w_parts.append(pair_w[keep])
    if not a_parts:
        return pl.DataFrame(schema=schema)
    A = np.concatenate(a_parts).astype(np.int32)
    B = np.concatenate(b_parts).astype(np.int32)
    W = np.concatenate(w_parts).astype(np.float64)
    return (
        pl.DataFrame({"anchor_item_id": A, "item_id": B, "pair_w": W})
        .group_by(["anchor_item_id", "item_id"])
        .agg(
            [
                pl.len().alias("co_count"),
                pl.col("pair_w").sum().alias("co_weight"),
            ]
        )
    )


def build_raw_history_graph(
    history_path: str | Path,
    snapshot_cutoff_us: int,
    *,
    window_hours: float = 168.0,
    max_items_per_user_group: int = 10,
    anchor_item_ids: Iterable[int] | None = None,
    event_weights: dict[str, float] | None = None,
    older_window_weight: float = 0.5,
    direction: str = "undirected",
    time_decay_tau_hours: float | None = None,
) -> pl.DataFrame:
    """Граф по всему логу (включая архивные items) с теми же окнами, что v2."""
    if direction not in ("undirected", "forward"):
        raise ValueError(f"Неизвестное direction: {direction!r}")
    weights = {"view": 1.0, "favorite": 2.0, "first_text_message": 4.0}
    if event_weights:
        weights.update({str(k): float(v) for k, v in event_weights.items()})
    if anchor_item_ids is None:
        anchors_arr = None
    else:
        anchors_arr = np.sort(
            np.unique(np.asarray(list(anchor_item_ids), dtype=np.int64))
        )
    window_us = int(float(window_hours) * US_PER_HOUR)
    recent = _raw_window_edges(
        history_path,
        snapshot_cutoff_us - window_us,
        snapshot_cutoff_us,
        max_items_per_user_group,
        anchors_arr,
        weights,
        direction=direction,
        time_decay_tau_hours=time_decay_tau_hours,
    )
    if older_window_weight <= 0:
        return recent
    older = _raw_window_edges(
        history_path,
        snapshot_cutoff_us - 2 * window_us,
        snapshot_cutoff_us - window_us,
        max_items_per_user_group,
        anchors_arr,
        weights,
        direction=direction,
        time_decay_tau_hours=time_decay_tau_hours,
    )
    if older.height == 0:
        return recent
    if recent.height == 0:
        return older.with_columns(
            (pl.col("co_weight") * float(older_window_weight)).alias("co_weight")
        )
    combined = recent.join(
        older,
        on=["anchor_item_id", "item_id"],
        how="full",
        suffix="_old",
        coalesce=True,
    )
    return combined.select(
        [
            "anchor_item_id",
            "item_id",
            (pl.col("co_count").fill_null(0) + pl.col("co_count_old").fill_null(0)).alias(
                "co_count"
            ),
            (
                pl.col("co_weight").fill_null(0)
                + float(older_window_weight) * pl.col("co_weight_old").fill_null(0)
            ).alias("co_weight"),
        ]
    )
