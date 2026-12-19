"""Направленный time-aware co-visitation граф внутри (microcat_id, region_id)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl

US_PER_HOUR = 3600 * 1_000_000

SEQ_FEATURES = [
    "seq_fwd_cnt",
    "seq_fwd_w",
    "seq_fwd24_cnt",
    "seq_fwd24_w",
    "seq_fwd_decay",
    "seq_rev_cnt",
    "seq_rev_w",
    "seq_rev24_cnt",
    "seq_rev24_w",
    "seq_rev_decay",
]


def _in_sorted(values: np.ndarray, sorted_unique: np.ndarray) -> np.ndarray:
    if sorted_unique.size == 0:
        return np.zeros(len(values), dtype=bool)
    pos = np.minimum(np.searchsorted(sorted_unique, values), sorted_unique.size - 1)
    return sorted_unique[pos] == values


def build_time_aware_pair_features(
    history_path: str | Path,
    catalog: pl.DataFrame,
    anchor_item_ids: Iterable[int],
    snapshot_cutoff_us: int,
    *,
    window_hours: float = 168.0,
    max_items_per_user_group: int = 10,
    event_weights: dict[str, float] | None = None,
) -> pl.DataFrame:
    """Направленные признаки пар (anchor_item_id, item_id) по истории до cutoff.

    В окне `(S - window, S]` для каждой группы `(user_id, microcat_id, region_id)`
    берутся последние `max_items_per_user_group` уникальных объявлений из каталога
    (сортировка по последнему событию). Для каждой пары A (раньше) и B (позже)
    считаются:
      - fwd-признаки для edge `(anchor=A, item=B)`: B interacted after A;
      - rev-признаки для edge `(anchor=B, item=A)`: A interacted before B.
    Вес события item — максимум по типам (`view=1`, `favorite=2`,
    `first_text_message=4`); учитывается только `anchor_item_id` из переданного
    множества (для join к пулу запросов).
    """
    if max_items_per_user_group < 2:
        raise ValueError("max_items_per_user_group должно быть >= 2")
    weights = {"view": 1.0, "favorite": 2.0, "first_text_message": 4.0}
    if event_weights:
        weights.update({str(k): float(v) for k, v in event_weights.items()})
    start_us = int(snapshot_cutoff_us - window_hours * US_PER_HOUR)

    schema = {
        "anchor_item_id": pl.Int32,
        "item_id": pl.Int32,
        **{name: (pl.UInt32 if name.endswith("_cnt") else pl.Float32) for name in SEQ_FEATURES},
    }
    anchors_arr = np.sort(np.unique(np.asarray(list(anchor_item_ids), dtype=np.int64)))
    if anchors_arr.size == 0:
        return pl.DataFrame(schema=schema)

    events = (
        pl.scan_parquet(history_path)
        .filter(
            (pl.col("event_time_offset_us") > start_us)
            & (pl.col("event_time_offset_us") <= snapshot_cutoff_us)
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
    w_expr = None
    for etype, weight in weights.items():
        cond = pl.col("event_type") == etype
        w_expr = (
            pl.when(cond).then(pl.lit(float(weight)))
            if w_expr is None
            else w_expr.when(cond).then(pl.lit(float(weight)))
        )
    w_expr = w_expr.otherwise(1.0)
    events = events.with_columns(w_expr.alias("ew"))
    ui = events.group_by(["user_id", "c_mc", "c_reg", "item_id"]).agg(
        [
            pl.col("ew").max().alias("iw"),
            pl.col("event_time_offset_us").max().alias("last_ts"),
        ]
    )
    del events
    ui = ui.sort(["user_id", "c_mc", "c_reg", "last_ts", "item_id"])
    ug = ui.group_by(["user_id", "c_mc", "c_reg"], maintain_order=True).agg(
        [
            pl.col("item_id").slice(-max_items_per_user_group).alias("items"),
            pl.col("iw").slice(-max_items_per_user_group).alias("weights"),
            pl.col("last_ts").slice(-max_items_per_user_group).alias("times"),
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
    flat_t = ug["times"].explode().to_numpy().astype(np.int64)
    del ug
    starts = np.zeros(len(lens), dtype=np.int64)
    starts[1:] = np.cumsum(lens)[:-1]

    a_parts: list[np.ndarray] = []
    b_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    gap_parts: list[np.ndarray] = []
    flag_parts: list[np.ndarray] = []
    for n in range(2, int(lens.max()) + 1):
        mask = lens == n
        if not mask.any():
            continue
        idx = starts[mask][:, None] + np.arange(n)[None, :]
        mat_i = flat_i[idx]
        mat_w = flat_w[idx]
        mat_t = flat_t[idx]
        for i in range(n):
            for j in range(i + 1, n):
                a = mat_i[:, i]
                b = mat_i[:, j]
                gap = (mat_t[:, j] - mat_t[:, i]).astype(np.float64) / US_PER_HOUR
                mask_f = _in_sorted(a, anchors_arr)
                if mask_f.any():
                    a_parts.append(a[mask_f].astype(np.int32))
                    b_parts.append(b[mask_f].astype(np.int32))
                    w_parts.append(mat_w[:, j][mask_f].astype(np.float32))
                    gap_parts.append(gap[mask_f].astype(np.float32))
                    flag_parts.append(np.ones(int(mask_f.sum()), dtype=np.int8))
                mask_r = _in_sorted(b, anchors_arr)
                if mask_r.any():
                    a_parts.append(b[mask_r].astype(np.int32))
                    b_parts.append(a[mask_r].astype(np.int32))
                    w_parts.append(mat_w[:, i][mask_r].astype(np.float32))
                    gap_parts.append(gap[mask_r].astype(np.float32))
                    flag_parts.append(np.zeros(int(mask_r.sum()), dtype=np.int8))
    if not a_parts:
        return pl.DataFrame(schema=schema)
    A = np.concatenate(a_parts)
    B = np.concatenate(b_parts)
    W = np.concatenate(w_parts)
    GAP = np.concatenate(gap_parts)
    FLAG = np.concatenate(flag_parts)
    decay = (W * np.exp(-np.minimum(GAP, window_hours) / 24.0)).astype(np.float32)
    del a_parts, b_parts, w_parts, gap_parts, flag_parts
    df = pl.DataFrame(
        {
            "anchor_item_id": A,
            "item_id": B,
            "w": W,
            "gap_h": GAP,
            "is_fwd": FLAG,
            "decay": decay,
        }
    )
    del A, B, W, GAP, FLAG, decay
    fwd = pl.col("is_fwd") == 1
    rev = pl.col("is_fwd") == 0
    near = pl.col("gap_h") <= 24.0
    wcol = pl.col("w")
    out = df.group_by(["anchor_item_id", "item_id"]).agg(
        [
            pl.when(fwd).then(1).otherwise(0).sum().cast(pl.UInt32).alias("seq_fwd_cnt"),
            pl.when(fwd).then(wcol).otherwise(0.0).sum().cast(pl.Float32).alias("seq_fwd_w"),
            pl.when(fwd & near)
            .then(1)
            .otherwise(0)
            .sum()
            .cast(pl.UInt32)
            .alias("seq_fwd24_cnt"),
            pl.when(fwd & near)
            .then(wcol)
            .otherwise(0.0)
            .sum()
            .cast(pl.Float32)
            .alias("seq_fwd24_w"),
            pl.when(fwd).then(pl.col("decay")).otherwise(0.0).sum().cast(pl.Float32).alias("seq_fwd_decay"),
            pl.when(rev).then(1).otherwise(0).sum().cast(pl.UInt32).alias("seq_rev_cnt"),
            pl.when(rev).then(wcol).otherwise(0.0).sum().cast(pl.Float32).alias("seq_rev_w"),
            pl.when(rev & near)
            .then(1)
            .otherwise(0)
            .sum()
            .cast(pl.UInt32)
            .alias("seq_rev24_cnt"),
            pl.when(rev & near)
            .then(wcol)
            .otherwise(0.0)
            .sum()
            .cast(pl.Float32)
            .alias("seq_rev24_w"),
            pl.when(rev).then(pl.col("decay")).otherwise(0.0).sum().cast(pl.Float32).alias("seq_rev_decay"),
        ]
    )
    return out.select(["anchor_item_id", "item_id"] + SEQ_FEATURES)
