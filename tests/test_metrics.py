import math

import numpy as np
import pytest

from avito_i2i.validation.metrics import (
    dcg_at_k,
    evaluate_queries,
    idcg_at_k,
    ndcg_at_k,
    paired_bootstrap_ci,
    per_query_scores,
    recall_at_k,
)


def test_dcg_and_idcg():
    assert dcg_at_k([1, 0, 1], 3) == pytest.approx(1.0 + 1.0 / math.log2(4))
    assert dcg_at_k([1, 1], 1) == pytest.approx(1.0)
    assert idcg_at_k(3, 2) == pytest.approx(1.0 + 1.0 / math.log2(3))
    assert idcg_at_k(0, 10) == 0.0


def test_ndcg_at_k():
    # Единственный релевантный item на второй позиции.
    val = ndcg_at_k([1, 2, 3], {2}, k=3)
    assert val == pytest.approx(1.0 / math.log2(3))
    # Верхняя граница.
    assert ndcg_at_k([7, 5], {7, 5}, k=10) == pytest.approx(1.0)
    # Пустое R_q.
    assert ndcg_at_k([1, 2, 3], set(), k=10) == 0.0
    # Короткий список не добивается до k, но IDCG считается по |R_q|.
    assert ndcg_at_k([1], {1, 2}, k=2) == pytest.approx(1.0 / (1.0 + 1.0 / math.log2(3)))


def test_recall_at_k():
    assert recall_at_k([1, 2, 3], {2, 4, 5}, k=3) == pytest.approx(1 / 3)
    assert recall_at_k([1, 2, 3], {1, 2, 3}, k=100) == pytest.approx(1.0)
    assert recall_at_k([1], set(), k=100) == 0.0


def test_evaluate_queries_handles_empty_relevant():
    rankings = {"q1": [2, 3], "q2": [1, 2]}
    relevant = {"q1": {2}, "q2": set()}
    res = evaluate_queries(rankings, relevant, k_ndcg=10, k_recall=100)
    assert res["n_queries"] == 2
    assert res["n_positive_queries"] == 1
    assert res["n_empty_queries"] == 1
    assert res["ndcg_at_k_mean_positive"] == pytest.approx(1.0)
    assert res["recall_at_k_mean_positive"] == pytest.approx(1.0)
    assert res["ndcg_at_k_mean_all"] == pytest.approx(0.5)
    assert res["recall_at_k_mean_all"] == pytest.approx(0.5)


def test_per_query_scores_filters_empty():
    qids, ndcgs, recalls = per_query_scores(
        {"q1": [1]}, {"q1": {1}, "q2": set()}, positive_only=True
    )
    assert qids == ["q1"]
    assert ndcgs.tolist() == [1.0]
    assert recalls.tolist() == [1.0]


def test_paired_bootstrap_ci_basic():
    a = np.array([1.0, 1.0, 1.0, 1.0])
    b = np.array([0.5, 0.5, 0.5, 0.5])
    res = paired_bootstrap_ci(a, b, n_samples=100, seed=0)
    assert res["mean_diff"] == pytest.approx(0.5)
    assert res["ci_low"] == pytest.approx(0.5)
    assert res["ci_high"] == pytest.approx(0.5)
    assert res["p_le_0"] == 0.0

    same = paired_bootstrap_ci(a, a, n_samples=100, seed=0)
    assert same["mean_diff"] == 0.0
    assert same["ci_low"] == 0.0 and same["ci_high"] == 0.0

    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0], [1.0, 2.0])
