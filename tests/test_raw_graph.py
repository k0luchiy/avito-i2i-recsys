from pathlib import Path

import polars as pl

from avito_i2i.snapshots.raw_graph import build_raw_history_graph

US_PER_HOUR = 3600 * 1_000_000


def _history(rows):
    return pl.DataFrame(
        rows,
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


def test_raw_graph_includes_archived_and_forward_direction(tmp_path: Path):
    # item 3 — «архивный» (его нет в каталоге, но attrs в истории есть).
    rows = [
        (1, 1, "view", -10 * US_PER_HOUR, 10, 100, 7),
        (1, 3, "view", -9 * US_PER_HOUR, 10, 100, 7),
        (1, 2, "view", -8 * US_PER_HOUR, 10, 100, 7),
        (2, 1, "view", -10 * US_PER_HOUR, 10, 100, 7),
        (2, 3, "favorite", -9 * US_PER_HOUR, 10, 100, 7),
    ]
    path = tmp_path / "history.parquet"
    _history(rows).write_parquet(path)

    g_und = build_raw_history_graph(
        path,
        0,
        window_hours=24,
        max_items_per_user_group=10,
        anchor_item_ids=[1],
        older_window_weight=0.0,
    )
    pairs = {(int(a), int(b)) for a, b in g_und.select(["anchor_item_id", "item_id"]).rows()}
    # Ребро 1 -> 3 (архивный) должно присутствовать.
    assert (1, 3) in pairs
    assert (1, 2) in pairs

    g_fwd = build_raw_history_graph(
        path,
        0,
        window_hours=24,
        max_items_per_user_group=10,
        anchor_item_ids=[1],
        older_window_weight=0.0,
        direction="forward",
        time_decay_tau_hours=10.0,
    )
    pairs_f = {(int(a), int(b)) for a, b in g_fwd.select(["anchor_item_id", "item_id"]).rows()}
    # item1 просмотрен раньше item2/item3 -> только исходящие 1->2, 1->3; обратных нет.
    assert pairs_f == {(1, 2), (1, 3)}

    empty = build_raw_history_graph(path, 0, anchor_item_ids=[], older_window_weight=0.0)
    assert empty.height == 0
