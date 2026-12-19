"""Кандидаты — соседи anchor по co-visitation графу."""
from __future__ import annotations

from typing import Mapping, Sequence

import polars as pl


def graph_to_neighbor_lists(graph: pl.DataFrame, *, score_col: str = "co_count") -> dict[int, list[int]]:
    """anchor_item_id -> item_id, отсортированные по score_col desc, item_id asc."""
    if score_col not in graph.columns:
        raise ValueError(f"В графе нет колонки {score_col!r}")
    ordered = graph.sort(
        ["anchor_item_id", score_col, "item_id"], descending=[False, True, False]
    )
    result: dict[int, list[int]] = {}
    for anchor, item in ordered.select(["anchor_item_id", "item_id"]).iter_rows():
        result.setdefault(int(anchor), []).append(int(item))
    return result


def select_top_by_i2i(
    requests: pl.DataFrame,
    graph: pl.DataFrame,
    messaged_by_user: Mapping[int, set[int]],
    *,
    top_k: int = 100,
    score_col: str = "co_count",
) -> dict[str, list[int]]:
    """Для каждого запроса взять до top_k соседей anchor по графу с исключениями."""
    neighbor_lists = graph_to_neighbor_lists(graph, score_col=score_col)
    result: dict[str, list[int]] = {}
    cols = ["request_id", "user_id", "anchor_item_id"]
    for row in requests.select(cols).iter_rows(named=True):
        anchor = int(row["anchor_item_id"])
        user = int(row["user_id"])
        pool: Sequence[int] = neighbor_lists.get(anchor, ())
        messaged = messaged_by_user.get(user, set())
        picked: list[int] = []
        for item in pool:
            if item == anchor or item in messaged:
                continue
            picked.append(int(item))
            if len(picked) >= top_k:
                break
        result[str(row["request_id"])] = picked
    return result
