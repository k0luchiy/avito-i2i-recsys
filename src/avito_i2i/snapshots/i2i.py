"""Co-visitation i2i-граф на снапшоте истории."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl

US_PER_HOUR = 3600 * 1_000_000


def build_i2i_graph(
    history_path: str | Path,
    catalog: pl.DataFrame,
    snapshot_cutoff_us: int,
    *,
    window_hours: float = 168.0,
    max_items_per_user_group: int = 10,
    anchor_item_ids: Iterable[int] | None = None,
) -> pl.DataFrame:
    """Построить co-visitation граф внутри групп (microcat_id, region_id).

    Берётся история в окне `(snapshot_cutoff - window, snapshot_cutoff]`; для каждой
    пары (user_id, microcat_id, region_id) оставляются последние
    `max_items_per_user_group` уникальных объявлений (по времени) из каталога.
    Пары считаются по числу общих user-group; если задан `anchor_item_ids`,
    сохраняются только рёбра, где anchor_item_id входит в это множество.

    Возвращает DataFrame с колонками anchor_item_id, item_id, co_count.
    """
    if max_items_per_user_group < 2:
        raise ValueError("max_items_per_user_group должно быть >= 2")
    window_us = int(window_hours * US_PER_HOUR)
    start_us = snapshot_cutoff_us - window_us

    events = (
        pl.scan_parquet(history_path)
        .filter(
            (pl.col("event_time_offset_us") > start_us)
            & (pl.col("event_time_offset_us") <= snapshot_cutoff_us)
        )
        .select(["user_id", "item_id", "event_time_offset_us"])
        .collect()
    )
    cat_attrs = catalog.select(["item_id", "microcat_id", "region_id"]).rename(
        {"microcat_id": "c_mc", "region_id": "c_reg"}
    )
    events = events.join(cat_attrs, on="item_id", how="inner")
    # Для каждого (user, group, item) берём время последнего события, затем
    # оставляем последние max_items_per_user_group уникальных item по времени.
    events = events.group_by(["user_id", "c_mc", "c_reg", "item_id"]).agg(
        pl.col("event_time_offset_us").max().alias("last_ts")
    )
    events = events.sort(["user_id", "c_mc", "c_reg", "last_ts", "item_id"])
    ug = events.group_by(["user_id", "c_mc", "c_reg"], maintain_order=True).agg(
        pl.col("item_id")
        .slice(-max_items_per_user_group)
        .alias("items")
    )
    del events

    lens = ug["items"].list.len().to_numpy()
    if anchor_item_ids is None:
        anchors_arr = None
    else:
        anchors_arr = np.sort(np.unique(np.asarray(list(anchor_item_ids), dtype=np.int64)))
    if anchors_arr is not None and len(anchors_arr) == 0:
        return pl.DataFrame(
            schema={
                "anchor_item_id": pl.Int32,
                "item_id": pl.Int32,
                "co_count": pl.UInt32,
            }
        )
    ug2 = ug.filter(lens >= 2)
    lens = lens[lens >= 2]
    if lens.size == 0:
        return pl.DataFrame(
            schema={
                "anchor_item_id": pl.Int32,
                "item_id": pl.Int32,
                "co_count": pl.UInt32,
            }
        )
    flat = ug2["items"].explode().to_numpy().astype(np.int64)
    starts = np.zeros(len(lens), dtype=np.int64)
    starts[1:] = np.cumsum(lens)[:-1]

    a_parts: list[np.ndarray] = []
    b_parts: list[np.ndarray] = []
    for n in range(2, int(lens.max()) + 1):
        mask = lens == n
        g_count = int(mask.sum())
        if g_count == 0:
            continue
        idx = starts[mask][:, None] + np.arange(n)[None, :]
        mat = flat[idx]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                a = mat[:, i]
                b = mat[:, j]
                if anchors_arr is None:
                    keep = np.ones(len(a), dtype=bool)
                else:
                    pos = np.minimum(
                        np.searchsorted(anchors_arr, a), len(anchors_arr) - 1
                    )
                    keep = anchors_arr[pos] == a
                if keep.any():
                    a_parts.append(a[keep])
                    b_parts.append(b[keep])

    if not a_parts:
        return pl.DataFrame(
            schema={
                "anchor_item_id": pl.Int32,
                "item_id": pl.Int32,
                "co_count": pl.UInt32,
            }
        )
    A = np.concatenate(a_parts).astype(np.int32)
    B = np.concatenate(b_parts).astype(np.int32)
    graph = (
        pl.DataFrame({"anchor_item_id": A, "item_id": B})
        .group_by(["anchor_item_id", "item_id"])
        .len()
        .rename({"len": "co_count"})
    )
    return graph


def _window_pair_stats(
    history_path: str | Path,
    catalog: pl.DataFrame,
    start_us: int,
    end_us: int,
    max_items_per_user_group: int,
    anchors_arr: np.ndarray | None,
    weights: dict[str, float],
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
        )
        .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
        .collect()
    )
    if events.height == 0:
        return pl.DataFrame(schema=schema)
    cat_attrs = catalog.select(["item_id", "microcat_id", "region_id"]).rename(
        {"microcat_id": "c_mc", "region_id": "c_reg"}
    )
    events = events.join(cat_attrs, on="item_id", how="inner")
    weight_expr = None
    for event_type, weight in weights.items():
        cond = pl.col("event_type") == event_type
        weight_expr = (
            pl.when(cond).then(pl.lit(float(weight)))
            if weight_expr is None
            else weight_expr.when(cond).then(pl.lit(float(weight)))
        )
    weight_expr = weight_expr.otherwise(1.0)
    events = events.with_columns(weight_expr.alias("ew"))
    ui = events.group_by(["user_id", "c_mc", "c_reg", "item_id"]).agg(
        pl.col("ew").max().alias("iw"),
        pl.col("event_time_offset_us").max().alias("last_ts"),
    )
    del events
    ui = ui.sort(["user_id", "c_mc", "c_reg", "last_ts", "item_id"])
    ug = ui.group_by(["user_id", "c_mc", "c_reg"], maintain_order=True).agg(
        [
            pl.col("item_id").slice(-max_items_per_user_group).alias("items"),
            pl.col("iw").slice(-max_items_per_user_group).alias("weights"),
        ]
    )
    del ui
    lens = ug["items"].list.len().to_numpy()
    ug2 = ug.filter(lens >= 2)
    lens = lens[lens >= 2]
    if lens.size == 0:
        return pl.DataFrame(schema=schema)
    flat_i = ug2["items"].explode().to_numpy().astype(np.int64)
    flat_w = ug2["weights"].explode().to_numpy().astype(np.float64)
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
        for i in range(n):
            for j in range(n):
                if i == j:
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
                if keep.any():
                    a_parts.append(a[keep])
                    b_parts.append(b[keep])
                    w_parts.append((mat_w[:, i] * mat_w[:, j])[keep])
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


def build_i2i_graph_weighted(
    history_path: str | Path,
    catalog: pl.DataFrame,
    snapshot_cutoff_us: int,
    *,
    window_hours: float = 168.0,
    max_items_per_user_group: int = 10,
    anchor_item_ids: Iterable[int] | None = None,
    event_weights: dict[str, float] | None = None,
    older_window_weight: float = 0.0,
) -> pl.DataFrame:
    """Event-weighted co-visitation граф внутри (microcat_id, region_id).

    Если `older_window_weight > 0`, дополнительно строится такой же граф на
    предыдущем окне той же длины `(S - 2*window, S - window]`, и его вклад
    добавляется с весом `older_window_weight`:
      `co_count = co_count_recent + co_count_old`,
      `co_weight = co_weight_recent + older_window_weight * co_weight_old`.
    """
    if max_items_per_user_group < 2:
        raise ValueError("max_items_per_user_group должно быть >= 2")
    if older_window_weight < 0:
        raise ValueError("older_window_weight должно быть >= 0")
    weights = {"view": 1.0, "favorite": 2.0, "first_text_message": 4.0}
    if event_weights:
        weights.update({str(k): float(v) for k, v in event_weights.items()})
    window_us = int(window_hours * US_PER_HOUR)
    if anchor_item_ids is None:
        anchors_arr = None
    else:
        anchors_arr = np.sort(np.unique(np.asarray(list(anchor_item_ids), dtype=np.int64)))

    recent = _window_pair_stats(
        history_path,
        catalog,
        snapshot_cutoff_us - window_us,
        snapshot_cutoff_us,
        max_items_per_user_group,
        anchors_arr,
        weights,
    )
    if older_window_weight <= 0:
        return recent
    older = _window_pair_stats(
        history_path,
        catalog,
        snapshot_cutoff_us - 2 * window_us,
        snapshot_cutoff_us - window_us,
        max_items_per_user_group,
        anchors_arr,
        weights,
    )
    if older.height == 0:
        return recent
    if recent.height == 0:
        return older.with_columns((pl.col("co_weight") * float(older_window_weight)).alias("co_weight"))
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
