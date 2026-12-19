"""Построение исторической валидации по отсечке T0 (см. docs/validation.md)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from avito_i2i.data.loaders import attach_anchor_attrs

US_PER_HOUR = 3600 * 1_000_000


@dataclass
class HistoricalSplit:
    """Запросы и цели для исторической отсечки T0."""

    cutoff_us: int
    requests: pl.DataFrame
    targets: pl.DataFrame
    request_window_hours: float = 6.0
    target_horizon_hours: float = 24.0

    @property
    def n_requests(self) -> int:
        return self.requests.height

    @property
    def n_targets(self) -> int:
        return self.targets.height

    @property
    def n_positive_requests(self) -> int:
        return self.targets["request_id"].n_unique()

    def relevant_positive(self) -> dict[str, set[int]]:
        """Словарь request_id -> множество target_item_id только для запросов с непустым R_q."""
        if self.targets.height == 0:
            return {}
        grouped = self.targets.group_by("request_id").agg(
            pl.col("target_item_id").implode().alias("items")
        )
        return {row["request_id"]: set(row["items"]) for row in grouped.iter_rows(named=True)}

    def positive_requests(self) -> pl.DataFrame:
        """Запросы, у которых R_q непуст (с атрибутами anchor)."""
        if self.targets.height == 0:
            return self.requests.head(0)
        ids = self.targets["request_id"].unique().to_list()
        return self.requests.filter(pl.col("request_id").is_in(ids))


def build_historical_split(
    history_path: str | Path,
    catalog: pl.DataFrame,
    cutoff_us: int,
    *,
    request_window_hours: float = 6.0,
    target_horizon_hours: float = 24.0,
    target_event_type: str = "first_text_message",
) -> HistoricalSplit:
    """Собрать запросы и допустимые цели на исторической отсечке.

    Запросы: последний `view` по паре (user_id, item_id) в окне
    `(cutoff_us - request_window_hours, cutoff_us]`, anchor присутствует в каталоге
    с непустыми microcat/region.

    Цели: первое `target_event_type` по паре (user_id, item_id) в окне
    `(cutoff_us, cutoff_us + target_horizon_hours]`, объявление есть в каталоге,
    та же microcat_id и region_id, что у anchor, и не совпадает с anchor.
    """
    req_window_us = int(request_window_hours * US_PER_HOUR)
    target_horizon_us = int(target_horizon_hours * US_PER_HOUR)
    req_start_us = cutoff_us - req_window_us
    target_end_us = cutoff_us + target_horizon_us
    lf = pl.scan_parquet(history_path)

    # 1) Запросы: последний view на пару (user, anchor) в окне.
    req = (
        lf.filter(
            (pl.col("event_type") == "view")
            & (pl.col("event_time_offset_us") > req_start_us)
            & (pl.col("event_time_offset_us") <= cutoff_us)
        )
        .select(["user_id", "item_id", "event_time_offset_us"])
        .collect()
    )
    req = (
        req.sort(["user_id", "item_id", "event_time_offset_us"])
        .group_by(["user_id", "item_id"])
        .agg(pl.col("event_time_offset_us").max().alias("anchor_view_offset_us"))
        .rename({"item_id": "anchor_item_id"})
    )
    req = req.with_columns(
        pl.concat_str(
            [
                pl.lit("r_"),
                pl.col("user_id").cast(pl.Utf8),
                pl.lit("_"),
                pl.col("anchor_item_id").cast(pl.Utf8),
            ]
        ).alias("request_id")
    )
    req = attach_anchor_attrs(req, catalog)
    # Anchor должен существовать в каталоге и иметь определимые microcat/region.
    req = req.filter(
        pl.col("anchor_microcat_id").is_not_null() & pl.col("anchor_region_id").is_not_null()
    ).select(
        [
            "request_id",
            "user_id",
            "anchor_item_id",
            "anchor_view_offset_us",
            "anchor_microcat_id",
            "anchor_region_id",
            "anchor_location_id",
        ]
    )

    # 2) Цели: первое сообщение в окне после отсечки.
    first_msg = (
        lf.filter(pl.col("event_type") == target_event_type)
        .select(["user_id", "item_id", "event_time_offset_us"])
        .collect()
        .group_by(["user_id", "item_id"])
        .agg(pl.col("event_time_offset_us").min().alias("t_first"))
    )
    tgt = first_msg.filter(
        (pl.col("t_first") > cutoff_us) & (pl.col("t_first") <= target_end_us)
    ).rename({"item_id": "target_item_id"})

    joined = req.join(tgt, on="user_id", how="inner")
    target_attrs = catalog.select(["item_id", "microcat_id", "region_id"]).rename(
        {
            "item_id": "target_item_id",
            "microcat_id": "target_microcat_id",
            "region_id": "target_region_id",
        }
    )
    joined = joined.join(target_attrs, on="target_item_id", how="inner")
    targets = (
        joined.filter(
            (pl.col("target_microcat_id") == pl.col("anchor_microcat_id"))
            & (pl.col("target_region_id") == pl.col("anchor_region_id"))
            & (pl.col("target_item_id") != pl.col("anchor_item_id"))
        )
        .select(["request_id", "user_id", "anchor_item_id", "target_item_id", "t_first"])
        .unique(subset=["request_id", "target_item_id"])
        .sort(["request_id", "target_item_id"])
    )

    return HistoricalSplit(
        cutoff_us=cutoff_us,
        requests=req.sort(["request_id"]),
        targets=targets,
        request_window_hours=request_window_hours,
        target_horizon_hours=target_horizon_hours,
    )
