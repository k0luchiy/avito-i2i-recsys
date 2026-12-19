"""Общие функции для экспериментов H-025/H-026 на кластере (numpy + pyarrow).

Читает кэш признаков `pool_v3.parquet` (qidx, user_id, item_id, rel + 94
признака), строит те же user-GroupKFold фолды, что в evaluate_ranker.py, и
считает per-query NDCG@10 / Recall@100 / hit@10 с парным бутстрепом.
Без polars (на login/вычислительных узлах кластера он несовместим с CPU).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402


class Pool:
    """Пул кандидатов, сгруппированный по запросам (qidx = номер запроса)."""

    __slots__ = (
        "qidx",
        "user_id",
        "item_id",
        "rel",
        "X",
        "feature_cols",
        "nq",
        "order_q",
        "starts",
        "ends",
        "item_s",
        "rel_s",
        "qidx_s",
    )

    def __init__(
        self,
        qidx: np.ndarray,
        user_id: np.ndarray,
        item_id: np.ndarray,
        rel: np.ndarray,
        X: np.ndarray,
        feature_cols: list[str],
    ) -> None:
        self.qidx = np.asarray(qidx, dtype=np.int64)
        self.user_id = np.asarray(user_id, dtype=np.int64)
        self.item_id = np.asarray(item_id, dtype=np.int64)
        self.rel = np.asarray(rel, dtype=np.int32)
        self.X = np.asarray(X, dtype=np.float32)
        self.feature_cols = list(feature_cols)
        self.nq = int(self.qidx.max()) + 1 if len(self.qidx) else 0
        self.order_q = np.argsort(self.qidx, kind="stable")
        self.qidx_s = self.qidx[self.order_q]
        q_all = np.arange(self.nq)
        self.starts = np.searchsorted(self.qidx_s, q_all)
        self.ends = np.searchsorted(self.qidx_s, q_all, side="right")
        self.item_s = self.item_id[self.order_q]
        self.rel_s = self.rel[self.order_q]

    @property
    def nrows(self) -> int:
        return int(self.qidx.size)

    def feature_index(self) -> dict[str, int]:
        return {c: i for i, c in enumerate(self.feature_cols)}

    def subset_rows(self, mask: np.ndarray) -> "Pool":
        return Pool(
            self.qidx[mask],
            self.user_id[mask],
            self.item_id[mask],
            self.rel[mask],
            self.X[mask],
            self.feature_cols,
        )


def load_pool(cache_path: str | Path, meta_path: str | Path | None = None) -> Pool:
    """Загрузить `pool_v3.parquet` в Pool (numpy-матрица признаков float32)."""
    cache_path = Path(cache_path)
    meta_path = Path(meta_path) if meta_path else Path(str(cache_path) + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_cols = list(meta["feature_cols"])
    cols = ["qidx", "user_id", "item_id", "rel"] + feature_cols
    table = pq.read_table(cache_path, columns=cols)
    n = table.num_rows
    qidx = table["qidx"].to_numpy(zero_copy_only=False).astype(np.int64)
    user_id = table["user_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    item_id = table["item_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    rel = table["rel"].to_numpy(zero_copy_only=False).astype(np.int32)
    X = np.empty((n, len(feature_cols)), dtype=np.float32)
    for j, c in enumerate(feature_cols):
        arr = table[c].to_numpy(zero_copy_only=False)
        X[:, j] = np.asarray(arr, dtype=np.float32)
    return Pool(qidx=qidx, user_id=user_id, item_id=item_id, rel=rel, X=X, feature_cols=feature_cols)


def _read_val_request_meta(val_requests_path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    t = pq.read_table(val_requests_path, columns=["request_id", "user_id"])
    rids = [str(x) for x in t["request_id"].to_pylist()]
    user_ids = t["user_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    return rids, user_ids, np.unique(user_ids)


def compute_user_folds(
    pool_user_ids: np.ndarray,
    val_requests_path: str | Path,
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Те же user-GroupKFold фолды, что в evaluate_ranker.py.

    Polars `Series.unique()` возвращает отсортированные значения (проверено на
    polars 2.1), поэтому np.unique даёт тот же порядок пользователей.
    """
    _, _, users_arr = _read_val_request_meta(val_requests_path)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(users_arr))
    fold_map = {int(users_arr[idx]): int(pos % n_folds) for pos, idx in enumerate(perm)}
    fold_arr = np.empty(len(pool_user_ids), dtype=np.int32)
    for i, u in enumerate(pool_user_ids):
        f = fold_map.get(int(u))
        if f is None:
            raise KeyError(f"user_id={u} отсутствует в val_requests")
        fold_arr[i] = f
    return fold_arr


def build_folds_and_samples(
    pool: Pool,
    val_requests_path: str | Path,
    *,
    n_folds: int = 5,
    max_neg: int = 50,
    seed: int = 42,
) -> tuple[np.ndarray, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Фолды и подвыборка негативов (до `max_neg` на запрос), как в evaluate_ranker."""
    _, _, users_arr = _read_val_request_meta(val_requests_path)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(users_arr))
    fold_map = {int(users_arr[idx]): int(pos % n_folds) for pos, idx in enumerate(perm)}
    fold_arr = np.array([fold_map[int(u)] for u in pool.user_id], dtype=np.int32)

    y = pool.rel
    qidx_arr = pool.qidx
    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for fold in range(n_folds):
        tr_mask = fold_arr != fold
        tr_idx = np.flatnonzero(tr_mask)
        va_idx = np.flatnonzero(~tr_mask)
        tr_y = y[tr_idx]
        tr_q = qidx_arr[tr_idx]
        pos_q = np.unique(tr_q[tr_y == 1])
        if pos_q.size == 0:
            raise RuntimeError("В обучающем фолде нет положительных кандидатов")
        keep_q = np.isin(tr_q, pos_q)
        tr_idx = tr_idx[keep_q]
        tr_y = y[tr_idx]
        tr_q = qidx_arr[tr_idx]
        n_queries = int(pos_q.size)
        neg_mean = max(float(np.sum(tr_y == 0)) / max(n_queries, 1), 1.0)
        neg_prob = min(1.0, max_neg / neg_mean)
        rnd = rng.random(len(tr_idx))
        sample_mask = (tr_y == 1) | (rnd < neg_prob)
        tr_idx = tr_idx[sample_mask]
        tr_y = y[tr_idx]
        tr_q = qidx_arr[tr_idx]
        order = np.argsort(tr_q, kind="stable")
        tr_idx = tr_idx[order]
        tr_y = tr_y[order]
        tr_q = tr_q[order]
        _, group_sizes = np.unique(tr_q, return_counts=True)
        out[fold] = (tr_idx, tr_y, tr_q, group_sizes, va_idx)
    return fold_arr, out


def compute_per_query_metrics(
    pool: Pool,
    val_targets_path: str | Path,
    val_requests_path: str | Path,
    scores: np.ndarray,
    *,
    k_ndcg: int = 10,
    k_recall: int = 100,
) -> dict[str, object]:
    """Per-query NDCG@10 / Recall@100 / hit@10 по скорам, выровненным с pool."""
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) != pool.nrows:
        raise ValueError(f"Длина scores {len(scores)} != pool {pool.nrows}")
    rids, user_ids_req, _ = _read_val_request_meta(val_requests_path)
    if pool.nq > len(rids):
        raise ValueError(f"val_requests {len(rids)} < nq {pool.nq}")
    rids = rids[: pool.nq]
    user_ids_req = user_ids_req[: pool.nq]

    tg = pq.read_table(val_targets_path, columns=["request_id"])
    target_rids = [str(x) for x in tg["request_id"].to_pylist()]
    rel_total = np.zeros(pool.nq, dtype=np.float64)
    rid_to_q = {rid: i for i, rid in enumerate(rids)}
    for rid in target_rids:
        qi = rid_to_q.get(rid)
        if qi is not None:
            rel_total[qi] += 1.0

    sc_s = scores[pool.order_q]
    item_s = pool.item_s
    rel_s = pool.rel_s
    starts = pool.starts
    ends = pool.ends
    discounts = 1.0 / np.log2(np.arange(1, k_ndcg + 1) + 1.0)

    ndcgs = np.zeros(pool.nq, dtype=np.float64)
    recalls = np.zeros(pool.nq, dtype=np.float64)
    hit10 = np.zeros(pool.nq, dtype=np.float64)
    for qi in range(pool.nq):
        s, e = int(starts[qi]), int(ends[qi])
        total = rel_total[qi]
        if e <= s or total <= 0:
            continue
        ord_local = np.lexsort((item_s[s:e], -sc_s[s:e]))
        top_rel = rel_s[s:e][ord_local[:k_ndcg]]
        dcg = float(np.dot(top_rel, discounts[: len(top_rel)]))
        idcg = float(np.sum(discounts[: min(k_ndcg, int(total))]))
        if idcg > 0:
            ndcgs[qi] = dcg / idcg
        hit10[qi] = 1.0 if float(top_rel.sum()) > 0 else 0.0
        recalls[qi] = float(rel_s[s:e][ord_local[:k_recall]].sum()) / float(total)
    return {
        "request_id": rids,
        "user_id": user_ids_req.tolist(),
        "ndcg": ndcgs,
        "recall": recalls,
        "hit10": hit10,
    }


def summarize_metrics(pq_metrics: dict[str, object]) -> dict[str, float]:
    ndcg = np.asarray(pq_metrics["ndcg"], dtype=np.float64)
    recall = np.asarray(pq_metrics["recall"], dtype=np.float64)
    hit10 = np.asarray(pq_metrics["hit10"], dtype=np.float64)
    return {
        "ndcg_at_10_mean_positive": float(ndcg.mean()),
        "recall_at_100_mean_positive": float(recall.mean()),
        "hit_at_10_positive": float(hit10.mean()),
        "n_queries": int(ndcg.size),
    }


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_samples: int = 2000,
    seed: int = 42,
) -> dict[str, float | int]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_samples, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_le_0": float((means <= 0).mean()),
        "n": int(len(diff)),
        "n_samples": int(n_samples),
    }


def _compare_arrays(
    pq_new: dict[str, object],
    pq_ref: dict[str, object],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict:
    rids_new = pq_new["request_id"]
    rids_ref = pq_ref["request_id"]
    ref_idx = {rid: i for i, rid in enumerate(rids_ref)}
    common = [i for i, rid in enumerate(rids_new) if rid in ref_idx]
    ni = np.asarray(common, dtype=np.int64)
    ri = np.asarray([ref_idx[rids_new[i]] for i in common], dtype=np.int64)
    return {
        "n_common": int(len(common)),
        "ndcg": paired_bootstrap_ci(
            np.asarray(pq_new["ndcg"], dtype=np.float64)[ni],
            np.asarray(pq_ref["ndcg"], dtype=np.float64)[ri],
            n_samples=bootstrap_samples,
            seed=bootstrap_seed,
        ),
        "recall": paired_bootstrap_ci(
            np.asarray(pq_new["recall"], dtype=np.float64)[ni],
            np.asarray(pq_ref["recall"], dtype=np.float64)[ri],
            n_samples=bootstrap_samples,
            seed=bootstrap_seed,
        ),
    }


def compare_with_baseline(
    pq_new: dict[str, object],
    baseline_path: str | Path,
    *,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 42,
) -> dict:
    t = pq.read_table(baseline_path, columns=["request_id", "ndcg", "recall"])
    base = {
        "request_id": [str(x) for x in t["request_id"].to_pylist()],
        "ndcg": t["ndcg"].to_numpy(zero_copy_only=False).astype(np.float64),
        "recall": t["recall"].to_numpy(zero_copy_only=False).astype(np.float64),
    }
    return _compare_arrays(
        pq_new, base, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed
    )


def compare_per_query(
    pq_new: dict[str, object],
    pq_ref: dict[str, object],
    *,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 42,
) -> dict:
    return _compare_arrays(
        pq_new, pq_ref, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed
    )


def save_per_query(pq_metrics: dict[str, object], path: str | Path) -> None:
    table = pa.table(
        {
            "request_id": pa.array(pq_metrics["request_id"], type=pa.string()),
            "user_id": pa.array(pq_metrics["user_id"], type=pa.int64()),
            "ndcg": pa.array(np.asarray(pq_metrics["ndcg"], dtype=np.float64), type=pa.float64()),
            "recall": pa.array(np.asarray(pq_metrics["recall"], dtype=np.float64), type=pa.float64()),
            "hit10": pa.array(np.asarray(pq_metrics["hit10"], dtype=np.float64), type=pa.float64()),
        }
    )
    pq.write_table(table, str(path), compression="zstd")


def within_query_percentile(pool: Pool, scores: np.ndarray) -> np.ndarray:
    """Перцентильный ранг скора внутри запроса (1 = лучший)."""
    scores = np.asarray(scores, dtype=np.float64)
    out = np.empty(len(scores), dtype=np.float32)
    starts, ends = pool.starts, pool.ends
    order_q = pool.order_q
    for qi in range(pool.nq):
        s, e = int(starts[qi]), int(ends[qi])
        idx = order_q[s:e]
        n = e - s
        if n <= 0:
            continue
        order = np.argsort(-scores[idx], kind="stable")
        ranks = np.empty(n, dtype=np.float32)
        # order[0] — лучший кандидат: ранг 1.0, худший — 1/n
        ranks[order] = (np.arange(n, 0, -1, dtype=np.float32)) / float(n)
        out[idx] = ranks
    return out


def top10_hit_set(pool: Pool, scores: np.ndarray) -> set[int]:
    scores = np.asarray(scores, dtype=np.float64)
    item_s = pool.item_s
    rel_s = pool.rel_s
    sc_s = scores[pool.order_q]
    starts, ends = pool.starts, pool.ends
    hits: set[int] = set()
    for qi in range(pool.nq):
        s, e = int(starts[qi]), int(ends[qi])
        if e <= s:
            continue
        ord_local = np.lexsort((item_s[s:e], -sc_s[s:e]))
        top = ord_local[:10]
        if rel_s[s:e][top].sum() > 0:
            hits.add(qi)
    return hits
