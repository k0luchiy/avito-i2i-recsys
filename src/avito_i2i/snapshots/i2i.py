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
        .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
        .collect()
    )
    cat_attrs = catalog.select(["item_id", "microcat_id", "region_id"]).rename(
        {"microcat_id": "c_mc", "region_id": "c_reg"}
    )
    events = events.join(cat_attrs, on="item_id", how="inner")
    # Для каждого (user, group, item) берём время последнего события, затем
    # оставляем max_items_per_user_group уникальных item: сначала приоритет
    # favorite/first_text_message, затем самые свежие view.
    events = events.with_columns(
        pl.col("event_type")
        .is_in(["favorite", "first_text_message"])
        .cast(pl.Int8)
        .alias("_is_intent")
    )
    events = events.group_by(["user_id", "c_mc", "c_reg", "item_id"]).agg(
        [
            pl.col("event_time_offset_us").max().alias("last_ts"),
            pl.col("_is_intent").max().alias("_is_intent"),
        ]
    )
    events = events.sort(
        ["user_id", "c_mc", "c_reg", "_is_intent", "last_ts", "item_id"]
    )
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
    *,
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
        pl.col("ew").max().alias("iw"),
        pl.col("event_time_offset_us").max().alias("last_ts"),
        pl.col("_is_intent").max().alias("_is_intent"),
    ]
    if event_type_features:
        ui_aggs += [
            pl.col("_has_view").max().alias("_has_view"),
            pl.col("_has_fav").max().alias("_has_fav"),
            pl.col("_has_msg").max().alias("_has_msg"),
        ]
    ui = events.group_by(["user_id", "c_mc", "c_reg", "item_id"]).agg(ui_aggs)
    del events
    # Сначала favorite/msg (приоритет намерения), затем свежие view; slice(-N)
    # оставляет последние N, поэтому intent-объявления не вытесняются.
    ui = ui.sort(
        ["user_id", "c_mc", "c_reg", "_is_intent", "last_ts", "item_id"]
    )
    ug_aggs = [
        pl.col("item_id").slice(-max_items_per_user_group).alias("items"),
        pl.col("iw").slice(-max_items_per_user_group).alias("weights"),
    ]
    if event_type_features:
        ug_aggs += [
            pl.col("_has_view").slice(-max_items_per_user_group).alias("has_view"),
            pl.col("_has_fav").slice(-max_items_per_user_group).alias("has_fav"),
            pl.col("_has_msg").slice(-max_items_per_user_group).alias("has_msg"),
        ]
    ug = ui.group_by(["user_id", "c_mc", "c_reg"], maintain_order=True).agg(ug_aggs)
    del ui
    lens = ug["items"].list.len().to_numpy()
    ug2 = ug.filter(lens >= 2)
    lens = lens[lens >= 2]
    if lens.size == 0:
        return pl.DataFrame(schema=schema)
    flat_i = ug2["items"].explode().to_numpy().astype(np.int64)
    flat_w = ug2["weights"].explode().to_numpy().astype(np.float64)
    flat_view = flat_fav = flat_msg = None
    if event_type_features:
        flat_view = ug2["has_view"].explode().to_numpy().astype(bool)
        flat_fav = ug2["has_fav"].explode().to_numpy().astype(bool)
        flat_msg = ug2["has_msg"].explode().to_numpy().astype(bool)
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
        if event_type_features:
            mat_view = flat_view[idx]
            mat_fav = flat_fav[idx]
            mat_msg = flat_msg[idx]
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
                    pair_w = mat_w[:, i] * mat_w[:, j]
                    w_parts.append(pair_w[keep])
                    if event_type_features:
                        has_msg = mat_msg[:, i] | mat_msg[:, j]
                        has_fav = mat_fav[:, i] | mat_fav[:, j]
                        msg_parts.append((pair_w * has_msg)[keep])
                        fav_parts.append((pair_w * (~has_msg & has_fav))[keep])
                        view_parts.append(
                            (pair_w * (~has_msg & ~has_fav))[keep]
                        )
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
    event_type_features: bool = False,
) -> pl.DataFrame:
    """Event-weighted co-visitation граф внутри (microcat_id, region_id).

    Если `older_window_weight > 0`, дополнительно строится такой же граф на
    предыдущем окне той же длины `(S - 2*window, S - window]`, и его вклад
    добавляется с весом `older_window_weight`:
      `co_count = co_count_recent + co_count_old`,
      `co_weight = co_weight_recent + older_window_weight * co_weight_old`.

    При `event_type_features=True` дополнительно разбивает `co_weight` на
    `co_msg_weight` (есть first_text_message у одного из item), `co_fav_weight`
    (favorite без message) и `co_view_weight` (только view); сумма трёх равна
    `co_weight`.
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
        event_type_features=event_type_features,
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
