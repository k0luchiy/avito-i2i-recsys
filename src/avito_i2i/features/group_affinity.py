"""Локальные гео-признаки пользователя и размеры групп каталога.

Все пользовательские агрегаты строятся строго по событиям с
`event_time_offset_us <= anchor_view_offset_us` (без будущих целей) и без
сырых ID в качестве признаков. Признаки join'ятся к кандидату по
`location_id` кандидата и группе `(microcat_id, region_id)` запроса.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

LOCATION_AFFINITY_FEATURES = [
    "user_loc_views",
    "user_loc_favs",
    "user_loc_msgs",
    "user_loc_events",
    "user_loc_share",
    "user_loc_fav_share",
    "user_loc_msg_share",
    "user_loc_has_fav",
]

CATALOG_GROUP_FEATURES = [
    "mc_reg_pool_size",
    "mc_reg_loc_pool_size",
    "loc_share_in_reg",
]


def build_user_location_affinity(
    history_path: str | Path,
    requests: pl.DataFrame,
    *,
    max_locations_per_request: int | None = 50,
) -> pl.DataFrame:
    """Таблица (request_id, location_id) -> агрегаты событий пользователя в локации.

    Учитываются view/favorite/first_text_message в той же `(microcat_id, region_id)`,
    что и anchor, строго до `anchor_view_offset_us` (якорь исключается).
    """
    empty_schema = {
        "request_id": pl.Utf8,
        "location_id": pl.Int32,
        "user_loc_views": pl.Float32,
        "user_loc_favs": pl.Float32,
        "user_loc_msgs": pl.Float32,
        "user_loc_events": pl.Float32,
        "user_loc_share": pl.Float32,
        "user_loc_fav_share": pl.Float32,
        "user_loc_msg_share": pl.Float32,
        "user_loc_has_fav": pl.Float32,
    }
    if requests.height == 0:
        return pl.DataFrame(schema=empty_schema)
    req = requests.select(
        [
            "request_id",
            "user_id",
            "anchor_item_id",
            "anchor_view_offset_us",
            "anchor_microcat_id",
            "anchor_region_id",
        ]
    )
    users = req["user_id"].unique().to_list()
    max_t = int(req["anchor_view_offset_us"].max())
    events = (
        pl.scan_parquet(history_path)
        .filter(
            pl.col("user_id").is_in(users)
            & (pl.col("event_time_offset_us") <= max_t)
            & pl.col("event_type").is_in(
                ["view", "favorite", "first_text_message"]
            )
            & pl.col("microcat_id").is_not_null()
            & pl.col("region_id").is_not_null()
        )
        .select(
            [
                "user_id",
                "item_id",
                "event_type",
                "event_time_offset_us",
                "microcat_id",
                "region_id",
                "location_id",
            ]
        )
        .collect()
    )
    if events.height == 0:
        return pl.DataFrame(schema=empty_schema)

    joined = events.join(req, on="user_id", how="inner").filter(
        (pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us"))
        & (pl.col("microcat_id") == pl.col("anchor_microcat_id"))
        & (pl.col("region_id") == pl.col("anchor_region_id"))
        & (pl.col("item_id") != pl.col("anchor_item_id"))
    )
    if joined.height == 0:
        return pl.DataFrame(schema=empty_schema)
    aff = (
        joined.group_by(["request_id", "location_id"])
        .agg(
            [
                (pl.col("event_type") == "view").sum().cast(pl.Float32).alias("user_loc_views"),
                (pl.col("event_type") == "favorite")
                .sum()
                .cast(pl.Float32)
                .alias("user_loc_favs"),
                (pl.col("event_type") == "first_text_message")
                .sum()
                .cast(pl.Float32)
                .alias("user_loc_msgs"),
                pl.len().cast(pl.Float32).alias("user_loc_events"),
            ]
        )
        .with_columns(
            [
                (
                    pl.col("user_loc_events")
                    / (pl.col("user_loc_events").sum().over("request_id") + 1e-6)
                ).cast(pl.Float32).alias("user_loc_share"),
                (
                    pl.col("user_loc_favs")
                    / (pl.col("user_loc_favs").sum().over("request_id") + 1e-6)
                ).cast(pl.Float32).alias("user_loc_fav_share"),
                (
                    pl.col("user_loc_msgs")
                    / (pl.col("user_loc_msgs").sum().over("request_id") + 1e-6)
                ).cast(pl.Float32).alias("user_loc_msg_share"),
                (pl.col("user_loc_favs") > 0).cast(pl.Float32).alias("user_loc_has_fav"),
            ]
        )
    )
    if max_locations_per_request is not None:
        aff = (
            aff.sort(["request_id", "user_loc_events", "location_id"], descending=[False, True, False])
            .with_columns(pl.col("location_id").cum_count().over("request_id").alias("_lrk"))
            .filter(pl.col("_lrk") <= int(max_locations_per_request))
            .drop("_lrk")
        )
    return aff.select(
        [
            "request_id",
            "location_id",
            *LOCATION_AFFINITY_FEATURES,
        ]
    )


def build_catalog_group_stats(catalog: pl.DataFrame) -> pl.DataFrame:
    """Размеры групп `(microcat_id, region_id)` и доля локации внутри региона."""
    group = (
        catalog.filter(
            pl.col("microcat_id").is_not_null() & pl.col("region_id").is_not_null()
        )
        .group_by(["microcat_id", "region_id"])
        .agg(pl.len().cast(pl.Float32).alias("mc_reg_pool_size"))
    )
    loc = (
        catalog.filter(
            pl.col("microcat_id").is_not_null()
            & pl.col("region_id").is_not_null()
            & pl.col("location_id").is_not_null()
        )
        .group_by(["microcat_id", "region_id", "location_id"])
        .agg(pl.len().cast(pl.Float32).alias("mc_reg_loc_pool_size"))
        .join(group, on=["microcat_id", "region_id"], how="left")
        .with_columns(
            (pl.col("mc_reg_loc_pool_size") / (pl.col("mc_reg_pool_size") + 1e-6))
            .cast(pl.Float32)
            .alias("loc_share_in_reg")
        )
    )
    return loc.select(
        ["microcat_id", "region_id", "location_id", *CATALOG_GROUP_FEATURES]
    )
