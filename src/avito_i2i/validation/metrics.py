"""Метрики ранжирования: NDCG@k, Recall@k и парный бутстреп."""
from __future__ import annotations

import math
from typing import Collection, Mapping, Sequence

import numpy as np


def dcg_at_k(relevances: Sequence[int | float], k: int) -> float:
    """DCG@k по списку бинарных/числовых релевантностей в порядке ранжирования."""
    if k <= 0:
        return 0.0
    return float(
        sum(float(rel) / math.log2(i + 2) for i, rel in enumerate(relevances[:k]))
    )


def idcg_at_k(n_relevant: int, k: int) -> float:
    """Идеальный DCG@k для `n_relevant` бинарных релевантных объявлений."""
    if k <= 0 or n_relevant <= 0:
        return 0.0
    return float(sum(1.0 / math.log2(i + 2) for i in range(min(k, n_relevant))))


def ndcg_at_k(ranked_ids: Sequence[int], relevant_ids: Collection[int], k: int = 10) -> float:
    """NDCG@k для одного запроса. Для пустого R_q возвращает 0.0 (см. docs/validation.md)."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    rels = [1 if item in relevant else 0 for item in list(ranked_ids)[:k]]
    ideal = idcg_at_k(len(relevant), k)
    return dcg_at_k(rels, k) / ideal if ideal > 0 else 0.0


def recall_at_k(ranked_ids: Sequence[int], relevant_ids: Collection[int], k: int = 100) -> float:
    """Recall@k для одного запроса. Для пустого R_q возвращает 0.0."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    return sum(1 for item in list(ranked_ids)[:k] if item in relevant) / len(relevant)


def per_query_scores(
    rankings: Mapping[str, Sequence[int]],
    relevant: Mapping[str, Collection[int]],
    *,
    k_ndcg: int = 10,
    k_recall: int = 100,
    positive_only: bool = True,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Вернуть qid'ы и массивы (ndcg, recall) по запросам.

    Если `positive_only=True`, запросы с пустым R_q исключаются.
    """
    qids: list[str] = []
    ndcgs: list[float] = []
    recalls: list[float] = []
    for qid, rel in relevant.items():
        if positive_only and len(rel) == 0:
            continue
        ranked = rankings.get(qid, [])
        qids.append(qid)
        ndcgs.append(ndcg_at_k(ranked, rel, k=k_ndcg))
        recalls.append(recall_at_k(ranked, rel, k=k_recall))
    return qids, np.asarray(ndcgs, dtype=float), np.asarray(recalls, dtype=float)


def evaluate_queries(
    rankings: Mapping[str, Sequence[int]],
    relevant: Mapping[str, Collection[int]],
    *,
    k_ndcg: int = 10,
    k_recall: int = 100,
    total_queries: int | None = None,
) -> dict[str, float | int]:
    """Сводные метрики по набору запросов.

    Возвращает обе трактовки усреднения: `mean_positive` (только запросы с
    непустым R_q) и `mean_all` (пустые R_q дают 0).

    `total_queries` позволяет передать общее число запросов, если в `relevant`
    лежат только запросы с непустым R_q (тогда `mean_all` делится на
    `total_queries`, а не на число ключей `relevant`).
    """
    n_queries = len(relevant) if total_queries is None else int(total_queries)
    n_positive = sum(1 for rel in relevant.values() if len(rel) > 0)
    if n_positive == 0:
        return {
            "n_queries": n_queries,
            "n_positive_queries": 0,
            "n_empty_queries": max(n_queries, 0),
            "ndcg_at_k": float("nan"),
            "ndcg_at_k_mean_positive": float("nan"),
            "ndcg_at_k_mean_all": 0.0,
            "recall_at_k": float("nan"),
            "recall_at_k_mean_positive": float("nan"),
            "recall_at_k_mean_all": 0.0,
        }

    _, ndcgs_pos, recalls_pos = per_query_scores(
        rankings, relevant, k_ndcg=k_ndcg, k_recall=k_recall, positive_only=True
    )
    if total_queries is None:
        _, ndcgs_all, recalls_all = per_query_scores(
            rankings, relevant, k_ndcg=k_ndcg, k_recall=k_recall, positive_only=False
        )
        ndcg_mean_all = float(ndcgs_all.mean())
        recall_mean_all = float(recalls_all.mean())
        n_empty = len(relevant) - n_positive
    else:
        ndcg_mean_all = float(ndcgs_pos.sum() / total_queries) if total_queries > 0 else 0.0
        recall_mean_all = float(recalls_pos.sum() / total_queries) if total_queries > 0 else 0.0
        n_empty = max(total_queries - n_positive, 0)
    return {
        "n_queries": n_queries,
        "n_positive_queries": n_positive,
        "n_empty_queries": n_empty,
        "ndcg_at_k": float(ndcgs_pos.mean()),
        "ndcg_at_k_mean_positive": float(ndcgs_pos.mean()),
        "ndcg_at_k_mean_all": ndcg_mean_all,
        "recall_at_k": float(recalls_pos.mean()),
        "recall_at_k_mean_positive": float(recalls_pos.mean()),
        "recall_at_k_mean_all": recall_mean_all,
    }


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_samples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """95% CI для средней разности `a - b` парным бутстрепом по запросам/пользователям."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Размеры выборок не совпадают: {a.shape} vs {b.shape}")
    if a.size == 0:
        nan = float("nan")
        return {"mean_diff": nan, "ci_low": nan, "ci_high": nan, "p_le_0": nan, "n": 0, "n_samples": n_samples}
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_samples, diff.size))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_le_0": float((boot <= 0).mean()),
        "n": int(diff.size),
        "n_samples": int(n_samples),
    }
