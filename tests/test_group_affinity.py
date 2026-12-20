from pathlib import Path

import polars as pl

from avito_i2i.features.group_affinity import (
    build_catalog_group_stats,
    build_user_location_affinity,
)

US_PER_HOUR = 3600 * 1_000_000


def test_catalog_group_stats():
    catalog = pl.DataFrame(
        {
            "item_id": [1, 2, 3, 4, 5],
            "microcat_id": [10, 10, 10, 10, 99],
            "region_id": [7, 7, 7, 7, 7],
            "location_id": [100, 100, 200, 200, 100],
        }
    )
    stats = build_catalog_group_stats(catalog)
    row = stats.filter(
        (pl.col("microcat_id") == 10)
        & (pl.col("region_id") == 7)
        & (pl.col("location_id") == 100)
    )
    assert row.height == 1
    assert float(row["mc_reg_pool_size"][0]) == 4.0
    assert float(row["mc_reg_loc_pool_size"][0]) == 2.0
    assert abs(float(row["loc_share_in_reg"][0]) - 0.5) < 1e-6


def test_user_location_affinity_causal(tmp_path: Path):
    history = pl.DataFrame(
        [
            # user1: item2 loc100 view, item3 loc200 fav, item4 loc200 view.
            (1, 2, "view", -5 * US_PER_HOUR, 10, 100, 7),
            (1, 3, "favorite", -4 * US_PER_HOUR, 10, 200, 7),
            (1, 4, "view", -3 * US_PER_HOUR, 10, 200, 7),
            # событие после anchor не должно учитываться
            (1, 2, "view", 1 * US_PER_HOUR, 10, 100, 7),
            # другая группа игнорируется
            (1, 5, "view", -2 * US_PER_HOUR, 99, 100, 7),
        ],
        schema={
            "user_id": pl.Int64,
            "item_id": pl.Int64,
            "event_type": pl.Utf8,
            "event_time_offset_us": pl.Int64,
            "microcat_id": pl.Int64,
            "location_id": pl.Int64,
            "region_id": pl.Int64,
        },
        orient="row",
    )
    path = tmp_path / "history.parquet"
    history.write_parquet(path)
    req = pl.DataFrame(
        {
            "request_id": ["r1"],
            "user_id": [1],
            "anchor_item_id": [1],
            "anchor_view_offset_us": [0],
            "anchor_microcat_id": [10],
            "anchor_region_id": [7],
        }
    )
    aff = build_user_location_affinity(path, req)
    assert aff.height == 2
    loc100 = aff.filter(pl.col("location_id") == 100)
    loc200 = aff.filter(pl.col("location_id") == 200)
    assert float(loc100["user_loc_events"][0]) == 1.0
    assert float(loc200["user_loc_events"][0]) == 2.0
    assert float(loc200["user_loc_favs"][0]) == 1.0
    assert abs(float(loc100["user_loc_share"][0]) - 1.0 / 3.0) < 1e-5
    assert abs(float(loc200["user_loc_share"][0]) - 2.0 / 3.0) < 1e-5
    assert float(loc200["user_loc_has_fav"][0]) == 1.0
