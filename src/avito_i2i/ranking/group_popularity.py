"""Baseline-кандидатогенерация по популярности в группе (microcat_id, region_id и др.)."""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import polars as pl


def group_top_to_lists(
    group_top: pl.DataFrame,
    group_keys: Sequence[str] = ("microcat_id", "region_id"),
) -> dict[tuple[int, ...], list[int]]:
    """Преобразовать таблицу топ-списков в словарь key(группы) -> [item_id...]."""
    keys = list(group_keys)
    ordered = group_top.sort(keys + ["rank_in_group"])
    result: dict[tuple[int, ...], list[int]] = {}
    cols = keys + ["item_id"]
    for row in ordered.select(cols).iter_rows():
        key = tuple(int(v) for v in row[:-1])
        result.setdefault(key, []).append(int(row[-1]))
    return result


def messaged_to_dict(
    messaged_pairs: pl.DataFrame,
    users: Iterable[int] | None = None,
) -> dict[int, set[int]]:
    """Словарь user_id -> множество item_id с first_text_message."""
    df = messaged_pairs
    if users is not None:
        users_list = list(dict.fromkeys(int(u) for u in users))
        df = df.filter(pl.col("user_id").is_in(users_list))
    if df.height == 0:
        return {}
    grouped = df.group_by("user_id").agg(pl.col("item_id").implode().alias("items"))
    return {int(row["user_id"]): set(row["items"]) for row in grouped.iter_rows(named=True)}


def select_top_by_group_popularity(
    requests: pl.DataFrame,
    group_lists: Mapping[tuple[int, ...], Sequence[int]],
    messaged_by_user: Mapping[int, set[int]],
    *,
    top_k: int = 100,
    key_cols: Sequence[str] = ("anchor_microcat_id", "anchor_region_id"),
) -> dict[str, list[int]]:
    """Для каждого запроса выбрать до `top_k` валидных item_id по популярности группы.

    Исключаются anchor_item_id и объявления из messaged_by_user[user_id].
    """
    result: dict[str, list[int]] = {}
    kcols = list(key_cols)
    cols = ["request_id", "user_id", "anchor_item_id"] + kcols
    for row in requests.select(cols).iter_rows(named=True):
        anchor = int(row["anchor_item_id"])
        user = int(row["user_id"])
        key = tuple(int(row[c]) for c in kcols)
        pool = group_lists.get(key, ())
        messaged = messaged_by_user.get(user, set())
        picked: list[int] = []
        for item in pool:
            item = int(item)
            if item == anchor or item in messaged:
                continue
            picked.append(item)
            if len(picked) >= top_k:
                break
        result[str(row["request_id"])] = picked
    return result
