"""Снапшоты популярности и топ-списков объявлений по группам."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import polars as pl


def build_item_event_counts(
    history_path: str | Path,
    cutoff_us: int,
    *,
    event_type: str = "view",
    window_hours: float | None = None,
) -> pl.DataFrame:
    """Число событий типа `event_type` по item_id за историю до `cutoff_us`.

    Если задан `window_hours`, учитываются только события в окне
    `(cutoff_us - window_hours, cutoff_us]`.
    """
    cond = (pl.col("event_time_offset_us") <= cutoff_us) & (
        pl.col("event_type") == event_type
    )
    if window_hours is not None:
        if window_hours <= 0:
            raise ValueError("window_hours должен быть положительным")
        window_start_us = int(cutoff_us - float(window_hours) * 3600 * 1_000_000)
        cond = cond & (pl.col("event_time_offset_us") > window_start_us)
    return (
        pl.scan_parquet(history_path)
        .filter(cond)
        .select(["item_id"])
        .group_by("item_id")
        .len()
        .rename({"len": "popularity"})
        .collect(engine="streaming")
    )


def build_item_activity_stats(
    history_path: str | Path,
    cutoff_us: int,
    *,
    recent_window_hours: float = 24.0,
    extra_window_hours: Sequence[float] = (),
) -> pl.DataFrame:
    """Статистики активности объявлений до cutoff_us: всего и по окнам.

    Возвращает item_id, views_all, favs_all, msgs_all, first_t, last_t и
    `views/favs/msgs_{W}h` для `recent_window_hours` (по умолчанию 24h) и
    дополнительных окон `extra_window_hours`. Всё считается одним проходом
    по истории до `cutoff_us` (стримингово).
    """
    windows: list[float] = []
    for w in [float(recent_window_hours), *[float(x) for x in extra_window_hours]]:
        if w <= 0:
            raise ValueError("окна активности должны быть положительными")
        if all(abs(w - old) > 1e-12 for old in windows):
            windows.append(w)

    lf = pl.scan_parquet(history_path)
    pre = lf.filter(pl.col("event_time_offset_us") <= cutoff_us)
    aggs = [
        (pl.col("event_type") == "view").sum().alias("views_all"),
        (pl.col("event_type") == "favorite").sum().alias("favs_all"),
        (pl.col("event_type") == "first_text_message").sum().alias("msgs_all"),
        pl.col("event_time_offset_us").min().alias("first_t"),
        pl.col("event_time_offset_us").max().alias("last_t"),
    ]
    window_cols: list[str] = []
    for w in windows:
        tag = f"{w:g}h"
        start_us = int(cutoff_us - w * 3600 * 1_000_000)
        in_win = pl.col("event_time_offset_us") > start_us
        for name, event_type in (
            ("views", "view"),
            ("favs", "favorite"),
            ("msgs", "first_text_message"),
        ):
            col = f"{name}_{tag}"
            window_cols.append(col)
            aggs.append(
                ((pl.col("event_type") == event_type) & in_win).sum().alias(col)
            )
    stats = pre.group_by("item_id").agg(aggs).collect(engine="streaming")
    return stats.with_columns([pl.col(c).fill_null(0) for c in window_cols])


def build_group_top_items(
    catalog: pl.DataFrame,
    item_counts: pl.DataFrame,
    *,
    top_n_per_group: int = 1000,
    score_col: str = "popularity",
    group_keys: Sequence[str] = ("microcat_id", "region_id"),
) -> pl.DataFrame:
    """Топ-N объявлений в каждой группе `group_keys` по популярности.

    Объявления без событий получают 0 и добираются по item_id (детерминированный
    тай-брейк). Возвращает колонки group_keys + item_id, score_col, rank_in_group.
    """
    keys = list(group_keys)
    missing = [k for k in keys if k not in catalog.columns]
    if missing:
        raise ValueError(f"В каталоге нет ключей группировки: {missing}")
    counts = item_counts.select(["item_id", score_col])
    base = (
        catalog.filter(pl.all_horizontal([pl.col(k).is_not_null() for k in keys]))
        .select(keys + ["item_id"])
        .join(counts, on="item_id", how="left")
        .with_columns(pl.col(score_col).fill_null(0).cast(pl.Int64))
    )
    ranked = (
        base.sort(
            keys + [score_col, "item_id"],
            descending=[False] * len(keys) + [True, False],
        )
        .with_columns(
            pl.col("item_id").cum_count().over(keys).alias("rank_in_group")
        )
        .filter(pl.col("rank_in_group") <= top_n_per_group)
    )
    return ranked.select(keys + ["item_id", score_col, "rank_in_group"])
