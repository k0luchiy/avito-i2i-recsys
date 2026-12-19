"""Поведенческие признаки пользователя вне группы anchor (строго до запроса)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import polars as pl

US_PER_HOUR = 3600 * 1_000_000

USER_ACTIVITY_FEATURES = [
    "user_events_1h",
    "user_events_6h",
    "user_events_24h",
    "user_events_7d",
    "user_views_24h",
    "user_favs_24h",
    "user_msgs_7d",
    "user_distinct_mc_24h",
    "user_distinct_items_24h",
    "user_fav_ratio_24h",
    "user_events_ratio_24h_7d",
    "user_age_last_h",
    "user_same_region_ratio_24h",
]


def build_user_activity_features(
    history_path: str | Path,
    requests: pl.DataFrame,
    *,
    windows_hours: Sequence[float] = (1.0, 6.0, 24.0, 168.0),
) -> pl.DataFrame:
    """Собрать query-level признаки активности пользователя до anchor.

    Используются только события пользователя со временем строго меньше
    `anchor_view_offset_us` (текущий view anchor исключается). Признаки
    агрегируются по всем микрокатегориям/регионам, а не только по группе
    anchor. Возвращает request_id + USER_ACTIVITY_FEATURES.
    """
    req = requests.select(
        [
            "request_id",
            "user_id",
            "anchor_item_id",
            "anchor_view_offset_us",
            "anchor_region_id",
        ]
    )
    if req.height == 0:
        return pl.DataFrame(
            schema={"request_id": pl.Utf8}
            | {c: pl.Float64 for c in USER_ACTIVITY_FEATURES}
        )
    users = req["user_id"].unique().to_list()
    max_t = int(req["anchor_view_offset_us"].max())
    events = (
        pl.scan_parquet(history_path)
        .filter(
            pl.col("user_id").is_in(users)
            & (pl.col("event_time_offset_us") <= max_t)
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
    joined = events.join(
        req.select(
            [
                "request_id",
                "user_id",
                "anchor_view_offset_us",
                "anchor_region_id",
            ]
        ),
        on="user_id",
        how="inner",
    ).filter(pl.col("event_time_offset_us") < pl.col("anchor_view_offset_us"))
    if joined.height == 0:
        out = req.select(["request_id"])
        for c in USER_ACTIVITY_FEATURES:
            fill_value = 99_999.0 if c == "user_age_last_h" else 0.0
            out = out.with_columns(pl.lit(fill_value, dtype=pl.Float64).alias(c))
        return out

    joined = joined.with_columns(
        ((pl.col("anchor_view_offset_us") - pl.col("event_time_offset_us")) / US_PER_HOUR).alias(
            "ago_h"
        )
    )
    w1, w6, w24, w7d = (float(x) for x in windows_hours)
    agg_exprs = [
        ((pl.col("ago_h") <= w1)).sum().alias("user_events_1h"),
        ((pl.col("ago_h") <= w6)).sum().alias("user_events_6h"),
        ((pl.col("ago_h") <= w24)).sum().alias("user_events_24h"),
        ((pl.col("ago_h") <= w7d)).sum().alias("user_events_7d"),
        (((pl.col("ago_h") <= w24) & (pl.col("event_type") == "view")))
        .sum()
        .alias("user_views_24h"),
        (((pl.col("ago_h") <= w24) & (pl.col("event_type") == "favorite")))
        .sum()
        .alias("user_favs_24h"),
        (((pl.col("ago_h") <= w7d) & (pl.col("event_type") == "first_text_message")))
        .sum()
        .alias("user_msgs_7d"),
        pl.col("microcat_id")
        .filter(pl.col("ago_h") <= w24)
        .n_unique()
        .alias("user_distinct_mc_24h"),
        pl.col("item_id")
        .filter(pl.col("ago_h") <= w24)
        .n_unique()
        .alias("user_distinct_items_24h"),
        pl.col("ago_h").min().alias("user_age_last_h"),
        (
            ((pl.col("ago_h") <= w24) & (pl.col("region_id") == pl.col("anchor_region_id")))
            .sum()
            .cast(pl.Float64)
            / (pl.col("ago_h") <= w24).sum().cast(pl.Float64).clip(1.0, None)
        ).alias("user_same_region_ratio_24h"),
    ]
    out = (
        joined.group_by("request_id")
        .agg(agg_exprs)
        .with_columns(
            [
                (
                    pl.col("user_favs_24h").cast(pl.Float64)
                    / pl.col("user_events_24h").cast(pl.Float64).clip(1.0, None)
                ).alias("user_fav_ratio_24h"),
                (
                    pl.col("user_events_24h").cast(pl.Float64)
                    / (pl.col("user_events_7d").cast(pl.Float64) + 1.0)
                ).alias("user_events_ratio_24h_7d"),
            ]
        )
    )
    out = req.select(["request_id"]).join(out, on="request_id", how="left")
    fill_zero = [
        c
        for c in USER_ACTIVITY_FEATURES
        if c != "user_age_last_h"
    ]
    return out.with_columns(
        [pl.col(c).fill_null(0).cast(pl.Float64) for c in fill_zero]
        + [pl.col("user_age_last_h").fill_null(99_999.0).cast(pl.Float64)]
    ).select(["request_id"] + USER_ACTIVITY_FEATURES)
