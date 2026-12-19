from pathlib import Path

import polars as pl

from avito_i2i.candidates.expansion import build_history_expansion_candidates
from avito_i2i.candidates.history import build_user_history_candidates
from avito_i2i.candidates.i2i import select_top_by_i2i
from avito_i2i.candidates.union import merge_priority_rankings, rerank_pool_by_weighted_rrf
from avito_i2i.ranking.group_popularity import (
    group_top_to_lists,
    select_top_by_group_popularity,
)
from avito_i2i.snapshots.i2i import build_i2i_graph
from avito_i2i.snapshots.popularity import build_group_top_items

US_PER_HOUR = 3600 * 1_000_000


def _catalog():
    return pl.DataFrame(
        {
            "item_id": [1, 2, 3, 4, 5],
            "microcat_id": [10, 10, 10, 10, 99],
            "location_id": [100, 100, 200, 100, 100],
            "region_id": [7, 7, 7, 7, 7],
        }
    )


def _events(rows):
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


def test_location_popularity_generic_keys():
    catalog = _catalog()
    counts = pl.DataFrame({"item_id": [1, 2, 3, 4, 5], "popularity": [10, 50, 5, 20, 1]})
    top = build_group_top_items(
        catalog, counts, top_n_per_group=10, group_keys=("microcat_id", "region_id", "location_id")
    )
    lists = group_top_to_lists(top, group_keys=("microcat_id", "region_id", "location_id"))
    # Локация 100: item2(50), item1(10), item4(20)? -> по популярности 2,4,1.
    assert lists[(10, 7, 100)] == [2, 4, 1]
    assert lists[(10, 7, 200)] == [3]
    req = pl.DataFrame(
        {
            "request_id": ["q1", "q2"],
            "user_id": [100, 101],
            "anchor_item_id": [1, 3],
            "anchor_microcat_id": [10, 10],
            "anchor_region_id": [7, 7],
            "anchor_location_id": [100, 200],
        }
    )
    res = select_top_by_group_popularity(
        req,
        lists,
        messaged_by_user={100: {2}},
        top_k=10,
        key_cols=("anchor_microcat_id", "anchor_region_id", "anchor_location_id"),
    )
    # q1: локация 100, anchor=1, messaged=2 -> [4].
    assert res["q1"] == [4]
    # q2: локация 200, anchor=3 -> пусто (item3 исключён).
    assert res["q2"] == []


def test_user_history_candidates_causal_and_excludes(tmp_path: Path):
    catalog = _catalog()
    rows = [
        # user1: свежий favorite item2 в пуле anchor 1, но item2 messaged -> исключить.
        (1, 2, "favorite", -2 * US_PER_HOUR, 10, 100, 7),
        (1, 2, "first_text_message", -1 * US_PER_HOUR, 10, 100, 7),
        # item4 смотрел недавно (-0.5ч), item3 смотрел давно (-10ч), item5 другая microcat.
        (1, 4, "view", int(-0.5 * US_PER_HOUR), 10, 100, 7),
        (1, 4, "view", -1 * US_PER_HOUR, 10, 100, 7),
        (1, 3, "view", -10 * US_PER_HOUR, 10, 100, 7),
        (1, 5, "view", -1 * US_PER_HOUR, 99, 100, 7),
        # событие после запроса не должно учитываться (item4 в будущем).
        (1, 4, "view", 1 * US_PER_HOUR, 10, 100, 7),
    ]
    history = _events(rows)
    history.write_parquet(tmp_path / "history.parquet")
    req = pl.DataFrame(
        {
            "request_id": ["q1"],
            "user_id": [1],
            "anchor_item_id": [1],
            "anchor_view_offset_us": [0],
            "anchor_microcat_id": [10],
            "anchor_region_id": [7],
            "anchor_location_id": [100],
        }
    )
    messaged = pl.DataFrame({"user_id": [1], "item_id": [2]})
    res = build_user_history_candidates(
        tmp_path / "history.parquet", catalog, req, messaged, top_k=10
    )
    # item4 (2 просмотра, свежий) выше item3 (1 просмотр, давно); item2 messaged; item5 другая microcat.
    assert res["q1"][0] == 4
    assert 2 not in res["q1"] and 5 not in res["q1"] and 1 not in res["q1"]


def test_weighted_i2i_graph_event_weights(tmp_path: Path):
    catalog = _catalog()
    rows = [
        # user2: view item3 (w=1) + favorite item4 (w=2) -> пара (3,4): co_count=1, co_weight=2.
        (2, 3, "view", -5 * US_PER_HOUR, 10, 100, 7),
        (2, 4, "favorite", -4 * US_PER_HOUR, 10, 100, 7),
        # user3: view item3 (w=1) + first_text_message item2 (w=4) -> пара (3,2): co_count=1, co_weight=4.
        (3, 3, "view", -5 * US_PER_HOUR, 10, 100, 7),
        (3, 2, "first_text_message", -4 * US_PER_HOUR, 10, 100, 7),
    ]
    history = _events(rows)
    history.write_parquet(tmp_path / "history.parquet")
    from avito_i2i.snapshots.i2i import build_i2i_graph_weighted

    graph = build_i2i_graph_weighted(
        tmp_path / "history.parquet",
        catalog,
        snapshot_cutoff_us=0,
        window_hours=24,
        max_items_per_user_group=10,
        anchor_item_ids=[3],
    )
    got = {
        int(r["item_id"]): (int(r["co_count"]), float(r["co_weight"]))
        for r in graph.filter(pl.col("anchor_item_id") == 3).iter_rows(named=True)
    }
    assert got == {4: (1, 2.0), 2: (1, 4.0)}


def test_i2i_graph_v1_keeps_last_visit_and_empty_anchors(tmp_path: Path):
    catalog = _catalog()
    rows = [
        # user1: item1 смотрел давно, затем item2, item3 и снова item1 в конце.
        # При max_items=2 должны остаться два последних уникальных по времени
        # визита: item3 (-8ч) и item1 (-1ч), а не первые item1/item2.
        (1, 1, "view", -10 * US_PER_HOUR, 10, 100, 7),
        (1, 2, "view", -9 * US_PER_HOUR, 10, 100, 7),
        (1, 3, "view", -8 * US_PER_HOUR, 10, 100, 7),
        (1, 1, "view", -1 * US_PER_HOUR, 10, 100, 7),
    ]
    history = _events(rows)
    history.write_parquet(tmp_path / "history.parquet")
    graph = build_i2i_graph(
        tmp_path / "history.parquet",
        catalog,
        snapshot_cutoff_us=0,
        window_hours=24,
        max_items_per_user_group=2,
        anchor_item_ids=[1],
    )
    pairs = {tuple(r) for r in graph.select(["anchor_item_id", "item_id"]).rows()}
    assert pairs == {(1, 3)}

    # Пустой anchor_item_ids не должен падать с IndexError.
    empty_v1 = build_i2i_graph(
        tmp_path / "history.parquet",
        catalog,
        snapshot_cutoff_us=0,
        window_hours=24,
        max_items_per_user_group=2,
        anchor_item_ids=[],
    )
    assert empty_v1.height == 0
    assert empty_v1.columns == ["anchor_item_id", "item_id", "co_count"]

    from avito_i2i.snapshots.i2i import build_i2i_graph_weighted

    empty_v2 = build_i2i_graph_weighted(
        tmp_path / "history.parquet",
        catalog,
        snapshot_cutoff_us=0,
        window_hours=24,
        max_items_per_user_group=2,
        anchor_item_ids=[],
    )
    assert empty_v2.height == 0
    assert empty_v2.columns == ["anchor_item_id", "item_id", "co_count", "co_weight"]


def test_i2i_graph_and_selection(tmp_path: Path):
    catalog = _catalog()
    rows = [
        # user1 в группе (10,7) смотрел [1,2,4]; user2 — [1,3].
        (1, 1, "view", -10 * US_PER_HOUR, 10, 100, 7),
        (1, 2, "view", -9 * US_PER_HOUR, 10, 100, 7),
        (1, 4, "view", -8 * US_PER_HOUR, 10, 100, 7),
        (2, 1, "view", -10 * US_PER_HOUR, 10, 100, 7),
        (2, 3, "view", -9 * US_PER_HOUR, 10, 100, 7),
        # user3 в другой microcat — рёбра с группой (10,7) не создаются.
        (3, 1, "view", -10 * US_PER_HOUR, 99, 100, 7),
        (3, 5, "view", -9 * US_PER_HOUR, 99, 100, 7),
    ]
    history = _events(rows)
    history.write_parquet(tmp_path / "history.parquet")
    graph = build_i2i_graph(
        tmp_path / "history.parquet",
        catalog,
        snapshot_cutoff_us=0,
        window_hours=24,
        max_items_per_user_group=10,
        anchor_item_ids=[1],
    )
    pairs = {tuple(r) for r in graph.select(["anchor_item_id", "item_id"]).rows()}
    assert pairs == {(1, 2), (1, 4), (1, 3)}
    # co_count у 1->2 = 1, 1->3 = 1, 1->4 = 1; тай-брейк по item_id.
    req = pl.DataFrame(
        {
            "request_id": ["q1"],
            "user_id": [1],
            "anchor_item_id": [1],
            "anchor_microcat_id": [10],
            "anchor_region_id": [7],
        }
    )
    res = select_top_by_i2i(req, graph, messaged_by_user={1: {2}}, top_k=10)
    assert res["q1"] == [3, 4]


def test_merge_priority_and_weighted_rrf():
    s1 = {"q1": [1, 2, 3], "q2": [10]}
    s2 = {"q1": [2, 3, 4], "q2": []}
    merged = merge_priority_rankings([s1, s2], top_k=3)
    assert merged["q1"] == [1, 2, 3]  # дубли убраны, top_k обрезает 4
    assert merged["q2"] == [10]

    # RRF не меняет состав пула, но может поменять порядок.
    s_a = {"q": [1, 2, 3]}
    s_b = {"q": [3, 2, 1]}
    pool = merge_priority_rankings([s_a, s_b], top_k=3)
    assert pool["q"] == [1, 2, 3]
    reranked = rerank_pool_by_weighted_rrf(
        pool, [s_a, s_b], weights=[1.0, 10.0], rrf_k=60.0, top_k=3
    )
    assert set(reranked["q"]) == {1, 2, 3}
    # при большом весе второго источника первым становится item3 (rank 1 в s_b)
    assert reranked["q"][0] == 3


def test_history_expansion_candidates_synthetic(tmp_path: Path):
    catalog = _catalog()
    rows = [
        # user1 (будущий запрос): anchor=1 и история item3.
        (1, 1, "view", -1 * US_PER_HOUR, 10, 100, 7),
        (1, 3, "view", -2 * US_PER_HOUR, 10, 100, 7),
        # другие пользователи связывают item3 с item4 и item2.
        (2, 3, "view", -5 * US_PER_HOUR, 10, 100, 7),
        (2, 4, "view", -4 * US_PER_HOUR, 10, 100, 7),
        (3, 3, "view", -5 * US_PER_HOUR, 10, 100, 7),
        (3, 2, "view", -4 * US_PER_HOUR, 10, 100, 7),
    ]
    history = _events(rows)
    history.write_parquet(tmp_path / "history.parquet")
    req = pl.DataFrame(
        {
            "request_id": ["q1"],
            "user_id": [1],
            "anchor_item_id": [1],
            "anchor_view_offset_us": [0],
            "anchor_microcat_id": [10],
            "anchor_region_id": [7],
            "anchor_location_id": [100],
        }
    )
    messaged = pl.DataFrame({"user_id": [1], "item_id": [2]})
    res, info = build_history_expansion_candidates(
        tmp_path / "history.parquet",
        catalog,
        req,
        messaged,
        cutoff_us=0,
        top_k=10,
        history_items_per_request=5,
        snapshot_lag_hours=0,
        window_hours=24,
    )
    # Кандидаты item4 (item2 исключён messaged); item1 = anchor исключён.
    assert res["q1"] == [4]
    assert info["requests_with_candidates"] == 1
