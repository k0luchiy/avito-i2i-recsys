"""Объединение ранжированных списков кандидатов из нескольких источников."""
from __future__ import annotations

from typing import Mapping, Sequence


def merge_priority_rankings(
    source_rankings: Sequence[Mapping[str, Sequence[int]]],
    *,
    top_k: int = 100,
) -> dict[str, list[int]]:
    """Объединить источники с приоритетом: источники идут в порядке списка.

    Внутри каждого источника сохраняется порядок кандидатов; дубли удаляются;
    результат по каждому запросу обрезается до `top_k`.
    """
    if not source_rankings:
        return {}
    all_keys: list[str] = []
    seen_keys: set[str] = set()
    for mapping in source_rankings:
        for key in mapping:
            if key not in seen_keys:
                seen_keys.add(key)
                all_keys.append(key)

    merged: dict[str, list[int]] = {}
    for rid in all_keys:
        seen_items: set[int] = set()
        out: list[int] = []
        for mapping in source_rankings:
            for item in mapping.get(rid, ()):
                item_int = int(item)
                if item_int in seen_items:
                    continue
                seen_items.add(item_int)
                out.append(item_int)
                if len(out) >= top_k:
                    break
            if len(out) >= top_k:
                break
        merged[rid] = out
    return merged


def rerank_pool_by_weighted_rrf(
    pool_rankings: Mapping[str, Sequence[int]],
    source_rankings: Sequence[Mapping[str, Sequence[int]]],
    weights: Sequence[float],
    *,
    rrf_k: float = 60.0,
    top_k: int = 100,
) -> dict[str, list[int]]:
    """Переранжировать фиксированный пул кандидатов по взвешенному RRF.

    Состав пула не меняется (Recall@100 сохраняется); для каждого запроса
    кандидаты из `pool_rankings[rid]` сортируются по
        score(item) = sum_s weight_s / (rrf_k + rank_s(item)),
    где `rank_s` — 1-based позиция item в списке источника s (если item там есть).
    Тай-брейк — по item_id.
    """
    if len(source_rankings) != len(weights):
        raise ValueError(
            f"Число весов ({len(weights)}) не совпадает с числом источников ({len(source_rankings)})"
        )
    result: dict[str, list[int]] = {}
    for rid, pool in pool_rankings.items():
        pool_items = [int(x) for x in pool]
        if not pool_items:
            result[rid] = []
            continue
        pool_set = set(pool_items)
        scores: dict[int, float] = {}
        for weight, mapping in zip(weights, source_rankings):
            if weight == 0:
                continue
            for rank, item in enumerate(mapping.get(rid, ()), start=1):
                item_int = int(item)
                if item_int in pool_set:
                    scores[item_int] = scores.get(item_int, 0.0) + float(weight) / (
                        rrf_k + rank
                    )
        ordered = sorted(pool_items, key=lambda it: (-scores.get(it, 0.0), it))
        result[rid] = ordered[:top_k]
    return result


def merge_weighted_rrf(
    source_rankings: Sequence[Mapping[str, Sequence[int]]],
    weights: Sequence[float],
    *,
    rrf_k: float = 60.0,
    top_k: int = 100,
) -> dict[str, list[int]]:
    """Отобрать top_k кандидатов из полного объединения источников по взвешенному RRF.

    В отличие от `rerank_pool_by_weighted_rrf`, пул не фиксируется заранее: каждый
    кандидат из любого источника получает score = Σ w_s / (rrf_k + rank_s(item)),
    затем выбираются top_k (сортировка по score desc, item_id asc).
    """
    if len(source_rankings) != len(weights):
        raise ValueError(
            f"Число весов ({len(weights)}) не совпадает с числом источников ({len(source_rankings)})"
        )
    all_keys: list[str] = []
    seen_keys: set[str] = set()
    for mapping in source_rankings:
        for key in mapping:
            if key not in seen_keys:
                seen_keys.add(key)
                all_keys.append(key)
    result: dict[str, list[int]] = {}
    for rid in all_keys:
        scores: dict[int, float] = {}
        for weight, mapping in zip(weights, source_rankings):
            if weight == 0:
                continue
            for rank, item in enumerate(mapping.get(rid, ()), start=1):
                item_int = int(item)
                scores[item_int] = scores.get(item_int, 0.0) + float(weight) / (rrf_k + rank)
        ordered = sorted(scores.keys(), key=lambda it: (-scores[it], it))
        result[rid] = ordered[:top_k]
    return result
