"""Liveness / return / unique-user статистики объявлений на снапшоте.

Все агрегаты считаются только по событиям с `event_time_offset_us <= cutoff_us`
(без будущих целей и без сырых ID в признаках). Используется streaming-группировка
Polars, чтобы не держать в памяти весь лог событий.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

US_PER_HOUR = 3600 * 1_000_000


def _unique_users_in_window(
    lf: pl.LazyFrame,
    *,
    event_type: str,
    cutoff_us: int,
    window_hours: float | None,
    out_col: str,
) -> pl.DataFrame:
    cond = (pl.col("event_type") == event_type) & (
        pl.col("event_time_offset_us") <= cutoff_us
    )
    if window_hours is not None:
        start_us = int(cutoff_us - float(window_hours) * US_PER_HOUR)
        cond = cond & (pl.col("event_time_offset_us") > start_us)
    return (
        lf.filter(cond)
        .group_by("item_id")
        .agg(pl.col("user_id").n_unique().cast(pl.UInt32).alias(out_col))
        .collect(engine="streaming")
    )


def build_item_liveness_stats(
    history_path: str | Path,
    cutoff_us: int,
) -> pl.DataFrame:
    """Уникальные пользователи по окнам и время последнего сообщения по item.

    Возвращает таблицу item_id +:
    views_unique_all/24h/168h, favs_unique_all/24h,
    msgs_unique_all/24h, msgs_last_t (время последнего first_text_message до cutoff).
    """
    lf = pl.scan_parquet(history_path)

    views_all = _unique_users_in_window(
        lf, event_type="view", cutoff_us=cutoff_us, window_hours=None,
        out_col="views_unique_all",
    )
    views_24h = _unique_users_in_window(
        lf, event_type="view", cutoff_us=cutoff_us, window_hours=24.0,
        out_col="views_unique_24h",
    )
    views_168h = _unique_users_in_window(
        lf, event_type="view", cutoff_us=cutoff_us, window_hours=168.0,
        out_col="views_unique_168h",
    )
    favs_all = _unique_users_in_window(
        lf, event_type="favorite", cutoff_us=cutoff_us, window_hours=None,
        out_col="favs_unique_all",
    )
    favs_24h = _unique_users_in_window(
        lf, event_type="favorite", cutoff_us=cutoff_us, window_hours=24.0,
        out_col="favs_unique_24h",
    )
    msgs_all = _unique_users_in_window(
        lf, event_type="first_text_message", cutoff_us=cutoff_us, window_hours=None,
        out_col="msgs_unique_all",
    )
    msgs_24h = _unique_users_in_window(
        lf, event_type="first_text_message", cutoff_us=cutoff_us, window_hours=24.0,
        out_col="msgs_unique_24h",
    )
    msgs_last = (
        lf.filter(
            (pl.col("event_type") == "first_text_message")
            & (pl.col("event_time_offset_us") <= cutoff_us)
        )
        .group_by("item_id")
        .agg(pl.col("event_time_offset_us").max().alias("msgs_last_t"))
        .collect(engine="streaming")
    )

    out = (
        views_all.join(views_24h, on="item_id", how="full", coalesce=True)
        .join(views_168h, on="item_id", how="full", coalesce=True)
        .join(favs_all, on="item_id", how="full", coalesce=True)
        .join(favs_24h, on="item_id", how="full", coalesce=True)
        .join(msgs_all, on="item_id", how="full", coalesce=True)
        .join(msgs_24h, on="item_id", how="full", coalesce=True)
        .join(msgs_last, on="item_id", how="full", coalesce=True)
    )
    count_cols = [
        "views_unique_all",
        "views_unique_24h",
        "views_unique_168h",
        "favs_unique_all",
        "favs_unique_24h",
        "msgs_unique_all",
        "msgs_unique_24h",
    ]
    return out.with_columns([pl.col(c).fill_null(0) for c in count_cols])
