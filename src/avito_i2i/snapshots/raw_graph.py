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
    event_type_features: bool = False,
) -> pl.DataFrame:
    schema = {
        "anchor_item_id": pl.Int32,
        "item_id": pl.Int32,
        "co_count": pl.UInt32,
        "co_weight": pl.Float64,
    }
    if event_type_features:
        schema.update(
            {
                "co_msg_weight": pl.Float64,
                "co_fav_weight": pl.Float64,
                "co_view_weight": pl.Float64,
            }
        )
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
    events = events.with_columns(
        pl.col("event_type")
        .is_in(["favorite", "first_text_message"])
        .cast(pl.Int8)
        .alias("_is_intent")
    )
    if event_type_features:
        events = events.with_columns(
            [
                (pl.col("event_type") == "view").cast(pl.Int8).alias("_has_view"),
                (pl.col("event_type") == "favorite").cast(pl.Int8).alias("_has_fav"),
                (pl.col("event_type") == "first_text_message")
                .cast(pl.Int8)
                .alias("_has_msg"),
            ]
        )

    ui_aggs = [
        pl.col("_ew").max().alias("iw"),
        pl.col("event_time_offset_us").max().alias("last_ts"),
        pl.col("_is_intent").max().alias("_is_intent"),
    ]
    if event_type_features:
        ui_aggs += [
            pl.col("_has_view").max().alias("_has_view"),
            pl.col("_has_fav").max().alias("_has_fav"),
            pl.col("_has_msg").max().alias("_has_msg"),
        ]
    ui = events.group_by(
        ["user_id", "microcat_id", "region_id", "item_id"]
    ).agg(ui_aggs)
    del events
    # Приоритет favorite/first_text_message над view, затем свежесть; slice(-N)
    # сохраняет intent-объявления, не давая длинной сессии view их вытеснить.
    ui = ui.sort(
        [
            "user_id",
            "microcat_id",
            "region_id",
            "_is_intent",
            "last_ts",
            "item_id",
        ]
    )
    ug_aggs = [
        pl.col("item_id").slice(-max_items_per_user_group).alias("items"),
        pl.col("iw").slice(-max_items_per_user_group).alias("weights"),
        pl.col("last_ts").slice(-max_items_per_user_group).alias("last_ts"),
    ]
    if event_type_features:
        ug_aggs += [
            pl.col("_has_view").slice(-max_items_per_user_group).alias("has_view"),
            pl.col("_has_fav").slice(-max_items_per_user_group).alias("has_fav"),
            pl.col("_has_msg").slice(-max_items_per_user_group).alias("has_msg"),
        ]
    ug = ui.group_by(
        ["user_id", "microcat_id", "region_id"], maintain_order=True
    ).agg(ug_aggs)
    del ui
    lens = ug["items"].list.len().to_numpy()
    ug = ug.filter(lens >= 2)
    lens = lens[lens >= 2]
    if lens.size == 0:
        return pl.DataFrame(schema=schema)

    flat_i = ug["items"].explode().to_numpy().astype(np.int64)
    flat_w = ug["weights"].explode().to_numpy().astype(np.float64)
    flat_t = ug["last_ts"].explode().to_numpy().astype(np.int64)
    flat_view = flat_fav = flat_msg = None
    if event_type_features:
        flat_view = ug["has_view"].explode().to_numpy().astype(bool)
        flat_fav = ug["has_fav"].explode().to_numpy().astype(bool)
        flat_msg = ug["has_msg"].explode().to_numpy().astype(bool)
    del ug
    starts = np.zeros(len(lens), dtype=np.int64)
    starts[1:] = np.cumsum(lens)[:-1]

    a_parts: list[np.ndarray] = []
    b_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    msg_parts: list[np.ndarray] = []
    fav_parts: list[np.ndarray] = []
    view_parts: list[np.ndarray] = []
    for n in range(2, int(lens.max()) + 1):
        mask = lens == n
        if not mask.any():
            continue
        idx = starts[mask][:, None] + np.arange(n)[None, :]
        mat_i = flat_i[idx]
        mat_w = flat_w[idx]
        mat_t = flat_t[idx]
        if event_type_features:
            mat_view = flat_view[idx]
            mat_fav = flat_fav[idx]
            mat_msg = flat_msg[idx]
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
                if event_type_features:
                    has_msg = mat_msg[:, i] | mat_msg[:, j]
                    has_fav = mat_fav[:, i] | mat_fav[:, j]
                    msg_parts.append((pair_w * has_msg)[keep])
                    fav_parts.append((pair_w * (~has_msg & has_fav))[keep])
                    view_parts.append((pair_w * (~has_msg & ~has_fav))[keep])
    if not a_parts:
        return pl.DataFrame(schema=schema)
    A = np.concatenate(a_parts).astype(np.int32)
    B = np.concatenate(b_parts).astype(np.int32)
    W = np.concatenate(w_parts).astype(np.float64)
    frame_data: dict[str, object] = {
        "anchor_item_id": A,
        "item_id": B,
        "pair_w": W,
    }
    agg_exprs = [
        pl.len().alias("co_count"),
        pl.col("pair_w").sum().alias("co_weight"),
    ]
    if event_type_features:
        frame_data["pair_msg"] = np.concatenate(msg_parts).astype(np.float64)
        frame_data["pair_fav"] = np.concatenate(fav_parts).astype(np.float64)
        frame_data["pair_view"] = np.concatenate(view_parts).astype(np.float64)
        agg_exprs += [
            pl.col("pair_msg").sum().alias("co_msg_weight"),
            pl.col("pair_fav").sum().alias("co_fav_weight"),
            pl.col("pair_view").sum().alias("co_view_weight"),
        ]
    return pl.DataFrame(frame_data).group_by(["anchor_item_id", "item_id"]).agg(agg_exprs)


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
    event_type_features: bool = False,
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
        event_type_features=event_type_features,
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
        event_type_features=event_type_features,
    )
    extra_weight_cols = (
        ["co_msg_weight", "co_fav_weight", "co_view_weight"]
        if event_type_features
        else []
    )
    if older.height == 0:
        return recent
    if recent.height == 0:
        exprs = [
            (pl.col("co_weight") * float(older_window_weight)).alias("co_weight")
        ] + [
            (pl.col(c) * float(older_window_weight)).alias(c)
            for c in extra_weight_cols
            if c in older.columns
        ]
        return older.with_columns(exprs)
    combined = recent.join(
        older,
        on=["anchor_item_id", "item_id"],
        how="full",
        suffix="_old",
        coalesce=True,
    )
    select_exprs: list[pl.Expr] = [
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
    for c in extra_weight_cols:
        if c in combined.columns:
            select_exprs.append(
                (
                    pl.col(c).fill_null(0)
                    + float(older_window_weight)
                    * pl.col(f"{c}_old").fill_null(0)
                ).alias(c)
            )
    return combined.select(select_exprs)
