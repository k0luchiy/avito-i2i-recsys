"""Загрузка и базовые преобразования данных каталога, истории и запросов."""
from __future__ import annotations

from pathlib import Path

import polars as pl

CATALOG_COLUMNS = ["item_id", "microcat_id", "location_id", "region_id"]
REQUEST_COLUMNS = ["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"]
ANCHOR_ATTR_COLUMNS = [
    "anchor_microcat_id",
    "anchor_region_id",
    "anchor_location_id",
]


def load_catalog(path: str | Path) -> pl.DataFrame:
    """Прочитать каталог объявлений с необходимыми колонками."""
    df = pl.read_parquet(path, columns=CATALOG_COLUMNS)
    missing = [c for c in CATALOG_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"В каталоге {path} нет колонок: {missing}")
    return df


def attach_anchor_attrs(requests: pl.DataFrame, catalog: pl.DataFrame) -> pl.DataFrame:
    """Добавить к запросам микро(категорию)/регион/локацию anchor из каталога."""
    attrs = catalog.select(["item_id", "microcat_id", "region_id", "location_id"]).rename(
        {
            "item_id": "anchor_item_id",
            "microcat_id": "anchor_microcat_id",
            "region_id": "anchor_region_id",
            "location_id": "anchor_location_id",
        }
    )
    return requests.join(attrs, on="anchor_item_id", how="left")


def load_requests(path: str | Path, catalog: pl.DataFrame | None = None) -> pl.DataFrame:
    """Прочитать requests.parquet; при необходимости сразу добавить атрибуты anchor."""
    df = pl.read_parquet(path, columns=REQUEST_COLUMNS)
    if catalog is not None:
        df = attach_anchor_attrs(df, catalog)
    return df


def load_first_message_pairs(history_path: str | Path, cutoff_us: int | None = None) -> pl.DataFrame:
    """Уникальные пары (user_id, item_id) с first_text_message.

    Если задан `cutoff_us`, учитываются только события с `event_time_offset_us <= cutoff_us`
    (выданная история до отсечки / момента сбора датасета).
    """
    lf = pl.scan_parquet(history_path).filter(pl.col("event_type") == "first_text_message")
    if cutoff_us is not None:
        lf = lf.filter(pl.col("event_time_offset_us") <= cutoff_us)
    return lf.select(["user_id", "item_id"]).unique().collect()
