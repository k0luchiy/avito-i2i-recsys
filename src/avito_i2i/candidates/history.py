"""Кандидаты из прямой истории пользователя (просмотры/избранное до запроса)."""
from __future__ import annotations

from pathlib import Path

import polars as pl

US_PER_HOUR = 3600 * 1_000_000


def build_user_history_table(
    history_path: str | Path,
    catalog: pl.DataFrame,
    requests: pl.DataFrame,
    messaged_pairs: pl.DataFrame,
    *,
    fav_weight: float = 5.0,
    recency_weight: float = 3.0,
    count_weight: float = 1.0,
) -> pl.DataFrame:
    """Таблица кандидатов из истории пользователя по каждому запросу.

    Берутся события `view`/`favorite` пользователя до `anchor_view_offset_us`, у
    которых каталоговая microcat_id/region_id совпадают с anchor. Исключаются anchor
    и объявления из `messaged_pairs` (выданная история up to cutoff).

    Колонки результата: request_id, item_id, n_events, n_fav, last_t, age_h, score.
    """
    req_cols = [
        "request_id",
        "user_id",
        "anchor_item_id",
        "anchor_view_offset_us",
        "anchor_microcat_id",
        "anchor_region_id",
    ]
    req = requests.select(req_cols)
    if req.height == 0:
        return pl.DataFrame(
            schema={
                "request_id": pl.Utf8,
                "item_id": pl.Int64,
                "n_events": pl.UInt32,
                "n_view": pl.UInt32,
                "n_fav": pl.UInt32,
                "last_t": pl.Int64,
                "last_view_t": pl.Int64,
                "last_fav_t": pl.Int64,
                "first_t": pl.Int64,
                "age_h": pl.Float64,
                "age_view_h": pl.Float64,
                "age_fav_h": pl.Float64,
                "first_age_h": pl.Float64,
                "span_h": pl.Float64,
                "score": pl.Float64,
            }
        )
    users = req["user_id"].unique().to_list()
    max_t = int(req["anchor_view_offset_us"].max())

    events = (
        pl.scan_parquet(history_path)
        .filter(
            pl.col("user_id").is_in(users)
            & (pl.col("event_time_offset_us") <= max_t)
            & pl.col("event_type").is_in(["view", "favorite"])
        )
        .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
        .collect()
    )
    cat_attrs = catalog.select(["item_id", "microcat_id", "region_id"]).rename(
        {"microcat_id": "c_mc", "region_id": "c_reg"}
    )
    events = events.join(cat_attrs, on="item_id", how="inner")
    joined = events.join(req, on="user_id", how="inner")
    joined = joined.filter(
        (pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us"))
        & (pl.col("c_mc") == pl.col("anchor_microcat_id"))
        & (pl.col("c_reg") == pl.col("anchor_region_id"))
        & (pl.col("item_id") != pl.col("anchor_item_id"))
    )

    # Исключаем объявления, по которым пользователь уже писал продавцу.
    if messaged_pairs.height > 0:
        msg_users = messaged_pairs.filter(pl.col("user_id").is_in(users))
        if msg_users.height > 0:
            joined = joined.join(
                msg_users.with_columns(pl.lit(1).alias("_is_msg")),
                on=["user_id", "item_id"],
                how="left",
            ).filter(pl.col("_is_msg").is_null()).drop("_is_msg")

    agg = (
        joined.group_by(["request_id", "item_id", "anchor_view_offset_us"])
        .agg(
            [
                pl.len().alias("n_events"),
                (pl.col("event_type") == "favorite").sum().alias("n_fav"),
                (pl.col("event_type") == "view").sum().alias("n_view"),
                pl.col("event_time_offset_us").max().alias("last_t"),
                pl.col("event_time_offset_us")
                .filter(pl.col("event_type") == "view")
                .max()
                .alias("last_view_t"),
                pl.col("event_time_offset_us")
                .filter(pl.col("event_type") == "favorite")
                .max()
                .alias("last_fav_t"),
                pl.col("event_time_offset_us").min().alias("first_t"),
            ]
        )
        .with_columns(
            [
                ((pl.col("anchor_view_offset_us") - pl.col("last_t")) / US_PER_HOUR).alias("age_h"),
                ((pl.col("anchor_view_offset_us") - pl.col("last_view_t")) / US_PER_HOUR).alias(
                    "age_view_h"
                ),
                ((pl.col("anchor_view_offset_us") - pl.col("last_fav_t")) / US_PER_HOUR).alias(
                    "age_fav_h"
                ),
                ((pl.col("anchor_view_offset_us") - pl.col("first_t")) / US_PER_HOUR).alias(
                    "first_age_h"
                ),
                ((pl.col("last_t") - pl.col("first_t")) / US_PER_HOUR).alias("span_h"),
            ]
        )
        .with_columns(
            (
                fav_weight * (pl.col("n_fav") > 0).cast(pl.Float64)
                + recency_weight / (1.0 + pl.col("age_h"))
                + count_weight * (pl.col("n_events").cast(pl.Float64).log1p())
            ).alias("score")
        )
        .drop("anchor_view_offset_us")
    )
    return agg


def user_history_table_to_candidates(table: pl.DataFrame, *, top_k: int = 100) -> dict[str, list[int]]:
    """Преобразовать таблицу истории в словарь request_id -> top_k item_id по score."""
    if table.height == 0:
        return {}
    top = (
        table.sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .with_columns(pl.col("item_id").cum_count().over("request_id").alias("rank_in_request"))
        .filter(pl.col("rank_in_request") <= top_k)
    )
    result: dict[str, list[int]] = {}
    for rid, items in (
        top.group_by("request_id", maintain_order=True)
        .agg(pl.col("item_id").implode().alias("items"))
        .iter_rows()
    ):
        result[str(rid)] = [int(x) for x in items]
    return result


def build_user_history_candidates(
    history_path: str | Path,
    catalog: pl.DataFrame,
    requests: pl.DataFrame,
    messaged_pairs: pl.DataFrame,
    *,
    top_k: int = 100,
    fav_weight: float = 5.0,
    recency_weight: float = 3.0,
    count_weight: float = 1.0,
) -> dict[str, list[int]]:
    """Для каждого запроса взять до `top_k` кандидатов из истории по score."""
    table = build_user_history_table(
        history_path,
        catalog,
        requests,
        messaged_pairs,
        fav_weight=fav_weight,
        recency_weight=recency_weight,
        count_weight=count_weight,
    )
    return user_history_table_to_candidates(table, top_k=top_k)
