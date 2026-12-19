from pathlib import Path

import polars as pl

from avito_i2i.data.loaders import load_catalog
from avito_i2i.ranking.group_popularity import (
    group_top_to_lists,
    messaged_to_dict,
    select_top_by_group_popularity,
)
from avito_i2i.snapshots.popularity import build_group_top_items, build_item_event_counts
from avito_i2i.validation.metrics import evaluate_queries
from avito_i2i.validation.splits import US_PER_HOUR, build_historical_split


def _make_synthetic(tmp_path: Path):
    catalog = pl.DataFrame(
        {
            "item_id": [1, 2, 3, 4, 5, 6],
            "microcat_id": [10, 10, 10, 10, 99, 10],
            "location_id": [100, 100, 100, 101, 100, 100],
            "region_id": [7, 7, 7, 7, 7, 8],
        }
    )
    catalog.write_parquet(tmp_path / "catalog.parquet")

    def ev(user, item, etype, hours, mc, reg):
        return {
            "user_id": user,
            "item_id": item,
            "event_type": etype,
            "event_time_offset_us": int(hours * US_PER_HOUR),
            "microcat_id": mc,
            "location_id": 100,
            "region_id": reg,
        }

    rows = [
        # Популярность до snapshot_cutoff = -6ч (события на -8ч).
        ev(10, 2, "view", -8, 10, 7),
        ev(11, 2, "view", -8, 10, 7),
        ev(12, 2, "view", -8, 10, 7),
        ev(10, 1, "view", -8, 10, 7),
        ev(10, 3, "view", -8, 10, 7),
        ev(11, 4, "view", -8, 10, 7),
        ev(13, 5, "view", -8, 99, 7),
        ev(14, 6, "view", -8, 10, 8),
        # Мессендж до cutoff: user1 уже писал по item2.
        ev(1, 2, "first_text_message", -2, 10, 7),
        # Запросы в окне (-6ч, cutoff=0]: последний view важен.
        ev(1, 1, "view", -4, 10, 7),
        ev(1, 1, "view", -1, 10, 7),
        ev(2, 3, "view", -1, 10, 7),
        # События после snapshot_cutoff не должны попадать в популярность.
        ev(20, 4, "view", -1, 10, 7),
        ev(21, 4, "view", -1, 10, 7),
        # Цели после cutoff (в первые 24 часа).
        ev(1, 3, "first_text_message", 1, 10, 7),  # допустимая цель для user1/anchor1
        ev(1, 5, "first_text_message", 1, 99, 7),  # другая microcat -> не цель
        ev(1, 1, "first_text_message", 1, 10, 7),  # сам anchor -> не цель
        ev(2, 4, "first_text_message", 2, 10, 7),  # допустимая цель для user2/anchor3
        ev(2, 2, "first_text_message", 30, 10, 7),  # за пределами 24ч -> не цель
    ]
    history = pl.DataFrame(rows)
    history.write_parquet(tmp_path / "history.parquet")
    return catalog, history


def test_split_counts_and_permissible_targets(tmp_path: Path):
    catalog, _ = _make_synthetic(tmp_path)
    split = build_historical_split(
        tmp_path / "history.parquet",
        catalog,
        cutoff_us=0,
        request_window_hours=6,
        target_horizon_hours=24,
    )
    # Уникальные запросы: (1,1), (2,3), (20,4), (21,4); последний view user1/item1 = -1ч.
    assert split.n_requests == 4
    assert split.n_positive_requests == 2
    req = split.requests.sort("request_id")
    assert set(req["request_id"].to_list()) == {"r_1_1", "r_2_3", "r_20_4", "r_21_4"}
    row_u1 = req.filter(pl.col("request_id") == "r_1_1").row(0, named=True)
    assert row_u1["anchor_view_offset_us"] == int(-1 * US_PER_HOUR)
    assert row_u1["anchor_microcat_id"] == 10 and row_u1["anchor_region_id"] == 7

    # Допустимые цели: (r_1_1 -> item3) и (r_2_3 -> item4).
    tg = split.targets.sort(["request_id", "target_item_id"])
    assert tg.select(["request_id", "target_item_id"]).rows() == [
        ("r_1_1", 3),
        ("r_2_3", 4),
    ]
    relevant = split.relevant_positive()
    assert relevant == {"r_1_1": {3}, "r_2_3": {4}}
    assert split.positive_requests().height == 2


def test_recent_popularity_window(tmp_path: Path):
    rows = [
        {
            "user_id": 1,
            "item_id": 10,
            "event_type": "view",
            "event_time_offset_us": int(-1 * US_PER_HOUR),
            "microcat_id": 1,
            "location_id": 1,
            "region_id": 1,
        },
        {
            "user_id": 2,
            "item_id": 10,
            "event_type": "view",
            "event_time_offset_us": int(-1 * US_PER_HOUR),
            "microcat_id": 1,
            "location_id": 1,
            "region_id": 1,
        },
        {
            "user_id": 3,
            "item_id": 10,
            "event_type": "view",
            "event_time_offset_us": int(-10 * US_PER_HOUR),
            "microcat_id": 1,
            "location_id": 1,
            "region_id": 1,
        },
        {
            "user_id": 4,
            "item_id": 11,
            "event_type": "view",
            "event_time_offset_us": int(-1 * US_PER_HOUR),
            "microcat_id": 1,
            "location_id": 1,
            "region_id": 1,
        },
        {
            "user_id": 5,
            "item_id": 11,
            "event_type": "view",
            "event_time_offset_us": int(1 * US_PER_HOUR),  # после cutoff
            "microcat_id": 1,
            "location_id": 1,
            "region_id": 1,
        },
    ]
    hist_path = tmp_path / "hist_window.parquet"
    pl.DataFrame(rows).write_parquet(hist_path)
    counts = build_item_event_counts(
        hist_path, cutoff_us=0, event_type="view", window_hours=6.0
    )
    pop = dict(counts.iter_rows())
    assert pop == {10: 2, 11: 1}
    counts_all = build_item_event_counts(hist_path, cutoff_us=0, event_type="view")
    assert dict(counts_all.iter_rows()) == {10: 3, 11: 1}


def test_popularity_cutoff_and_baseline_selection(tmp_path: Path):
    catalog, _ = _make_synthetic(tmp_path)
    # Snapshot cutoff = -6ч: события после -6ч не должны учитываться.
    counts = build_item_event_counts(tmp_path / "history.parquet", cutoff_us=-6 * US_PER_HOUR, event_type="view")
    pop = dict(counts.iter_rows())
    assert pop.get(2) == 3
    assert pop.get(4) == 1  # только событие на -8ч; два view на -1ч не считаются
    group_top = build_group_top_items(catalog, counts, top_n_per_group=100)
    lists = group_top_to_lists(group_top)
    # В группе (10,7): item2(3), затем item1/item3/item4 с 1 по возрастанию item_id.
    assert lists[(10, 7)][:4] == [2, 1, 3, 4]
    assert (10, 8) in lists and (99, 7) in lists

    split = build_historical_split(
        tmp_path / "history.parquet", catalog, cutoff_us=0,
        request_window_hours=6, target_horizon_hours=24,
    )
    messaged = messaged_to_dict(
        pl.DataFrame({"user_id": [1], "item_id": [2]}),
        users=[1, 2],
    )
    rankings = select_top_by_group_popularity(
        split.positive_requests(), lists, messaged, top_k=100
    )
    # user1: anchor=1, messaged=2 -> первые кандидаты 3,4,6? (в группе 10,7: 3,4)
    assert rankings["r_1_1"][0] == 3
    assert 1 not in rankings["r_1_1"] and 2 not in rankings["r_1_1"]
    # user2: anchor=3 -> первый кандидат item2 (3 просмотра), затем item1, item4.
    assert rankings["r_2_3"][:3] == [2, 1, 4]

    metrics = evaluate_queries(rankings, split.relevant_positive(), k_ndcg=10, k_recall=100, total_queries=3)
    assert metrics["n_queries"] == 3
    assert metrics["n_positive_queries"] == 2
    assert metrics["n_empty_queries"] == 1
    assert metrics["ndcg_at_k_mean_positive"] > 0
    assert metrics["recall_at_k_mean_positive"] == 1.0
    # mean_all делится на total_queries=3, а не на число ключей relevant.
    assert metrics["ndcg_at_k_mean_all"] == metrics["ndcg_at_k_mean_positive"] * 2 / 3
