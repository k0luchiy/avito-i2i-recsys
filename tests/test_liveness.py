from pathlib import Path

import polars as pl

from avito_i2i.features.liveness import build_item_liveness_stats

US_PER_HOUR = 3600 * 1_000_000


def test_build_item_liveness_stats_windows(tmp_path: Path):
    rows = [
        (1, 10, "view", -2 * US_PER_HOUR),
        (1, 10, "view", -1 * US_PER_HOUR),
        (2, 10, "view", -30 * US_PER_HOUR),
        (3, 10, "favorite", -5 * US_PER_HOUR),
        (1, 10, "first_text_message", -5 * US_PER_HOUR),
        (2, 10, "first_text_message", -100 * US_PER_HOUR),
    ]
    df = pl.DataFrame(
        rows,
        schema={
            "user_id": pl.Int64,
            "item_id": pl.Int64,
            "event_type": pl.Utf8,
            "event_time_offset_us": pl.Int64,
        },
        orient="row",
    )
    path = tmp_path / "history.parquet"
    df.write_parquet(path)
    out = build_item_liveness_stats(path, cutoff_us=0).to_dicts()
    assert len(out) == 1
    r = out[0]
    assert r["views_unique_all"] == 2
    assert r["views_unique_24h"] == 1
    assert r["views_unique_168h"] == 2
    assert r["favs_unique_all"] == 1
    assert r["favs_unique_24h"] == 1
    assert r["msgs_unique_all"] == 2
    assert r["msgs_unique_24h"] == 1
    assert r["msgs_last_t"] == -5 * US_PER_HOUR
