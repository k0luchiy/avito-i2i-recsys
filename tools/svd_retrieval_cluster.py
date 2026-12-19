#!/usr/bin/env python3
"""SVD-retrieval на причинном user-item снапшоте (запуск на CPU-узле кластера).

Обучает усечённое SVD на разреженной матрице user×item (события до `S = T0 - 6ч`,
вес событий view=1, favorite=2, first_text_message=4), нормирует item-эмбеддинги
и для каждого валидационного запроса ищет top-K кандидатов в группе
`(microcat_id, region_id)` по косинусу запроса:
    q = alpha * emb(anchor) + (1-alpha) * weighted_mean(emb(history_items))
с исключением anchor и уже написанных объявлений (`val_messaged.parquet`).

Скрипт также считает покрытие/Recall и парный бутстреп относительно текущего пула
H-012 (`val_existing_pool.parquet`). Зависимости: numpy, scipy, scikit-learn,
pyarrow (есть в `/opt/conda/bin/python3` на кластере).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

EXCLUDE_SCORE = -np.inf
# item_id в каталоге знаковые (int32) и могут быть отрицательными; -1 в каталоге
# отсутствует и используется только как padding в retrieved.
MISSING_ID = -1


def _read_table(path: str | Path, columns: list[str] | None = None) -> dict[str, np.ndarray]:
    table = pq.read_table(path, columns=columns)
    out: dict[str, np.ndarray] = {}
    for name in table.column_names:
        col = table.column(name)
        if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
            out[name] = np.asarray(col.to_pylist(), dtype=object)
        else:
            out[name] = col.to_numpy(zero_copy_only=False)
    return out


def _map_strings(values: np.ndarray, mapping: dict[str, int]) -> np.ndarray:
    return np.fromiter((mapping.get(str(v), -1) for v in values), dtype=np.int64, count=len(values))


def _find_sorted(ids: np.ndarray, values: np.ndarray) -> np.ndarray:
    if len(ids) == 0:
        return np.full(len(values), -1, dtype=np.int64)
    pos = np.searchsorted(ids, values)
    pos_c = np.minimum(pos, len(ids) - 1)
    valid = ids[pos_c] == values
    return np.where(valid, pos_c, -1).astype(np.int64)


def _paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, *, n_samples: int = 2000, seed: int = 42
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
    }


def _load_csr(path: str | Path) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    shape = tuple(int(x) for x in z["shape"])
    matrix = sparse.csr_matrix(
        (z["data"].astype(np.float32), z["indices"], z["indptr"]), shape=shape
    )
    user_ids = z["user_ids"].astype(np.int64)
    item_ids = z["item_ids"].astype(np.int64)
    return matrix, user_ids, item_ids


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 0
    matrix = matrix / np.where(norms > 0, norms, 1.0).astype(np.float32)
    matrix[~nonzero] = 0.0
    return matrix.astype(np.float32, copy=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="config.py эксперимента; CLI-аргументы имеют приоритет")
    parser.add_argument("--experiment-id", default=None, help="id эксперимента для results.json (по умолчанию из config)")
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--n-iter", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--item-normalize", choices=["l2", "none"], default=None)
    parser.add_argument("--alpha-anchor", type=float, default=None)
    parser.add_argument("--history-weight-col", default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=None)
    parser.add_argument("--bootstrap-seed", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--limit-requests", type=int, default=0, help="smoke: только первые N запросов")
    args = parser.parse_args(argv)

    defaults = {
        "input_dir": "artifacts/cluster_upload",
        "output_dir": "artifacts/runs/E-20261216-svd-retrieval",
        "experiment_id": "E-20261216-svd-retrieval",
        "rank": 64,
        "n_iter": 4,
        "top_k": 300,
        "item_normalize": "l2",
        "alpha_anchor": 0.5,
        "history_weight_col": "score",
        "bootstrap_samples": 2000,
        "bootstrap_seed": 42,
        "seed": 42,
    }
    if args.config:
        root = Path(__file__).resolve().parents[1]
        if str(root / "src") not in sys.path:
            sys.path.insert(0, str(root / "src"))
        from avito_i2i.core.config import load_config

        cfg = load_config(args.config)
        defaults.update(cfg.get("retrieval", {}))
        defaults["experiment_id"] = str(
            cfg.get("experiment", {}).get("id", defaults["experiment_id"])
        )
    for key, value in defaults.items():
        current = getattr(args, key, None)
        if current is None:
            setattr(args, key, value)
    if not args.input_dir or not args.output_dir:
        raise SystemExit("Нужны --input-dir и --output-dir (или --config)")
    if int(args.top_k) < 100:
        raise SystemExit("--top-k должен быть >= 100: метрики и coverage считаются на top-100")

    t0 = time.time()
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 1. SVD user-item ----------
    print("[svd] loading CSR ...", flush=True)
    matrix, user_ids, item_ids = _load_csr(in_dir / "ui_csr_validation.npz")
    n_users, n_items = matrix.shape
    matrix_nnz = int(matrix.nnz)
    print(f"[svd] matrix={matrix.shape} nnz={matrix_nnz} ({time.time() - t0:.1f}s)", flush=True)
    svd = TruncatedSVD(
        n_components=int(args.rank),
        algorithm="randomized",
        n_iter=int(args.n_iter),
        random_state=int(args.seed),
    )
    svd.fit(matrix)
    components = np.asarray(svd.components_)
    explained = float(np.sum(svd.explained_variance_ratio_))
    print(
        f"[svd] fit done: rank={args.rank}, explained_var={explained:.4f} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )
    del matrix
    gc.collect()
    item_emb = np.ascontiguousarray(components.T)
    del components, svd
    gc.collect()
    if args.item_normalize == "l2":
        item_emb = _normalize_rows(item_emb)
    elif args.item_normalize != "none":
        raise SystemExit(f"Неизвестный item_normalize: {args.item_normalize!r}")
    print(
        f"[svd] item_emb={item_emb.shape} dtype={item_emb.dtype} "
        f"normalize={args.item_normalize} ({item_emb.nbytes / 1e9:.2f} GB, "
        f"{time.time() - t0:.1f}s)",
        flush=True,
    )

    attrs = np.load(in_dir / "vocab_item_attrs.npz", allow_pickle=False)
    microcat = attrs["microcat"].astype(np.int64)
    region = attrs["region"].astype(np.int64)
    del attrs
    if len(microcat) != n_items or len(region) != n_items:
        raise SystemExit(
            f"vocab_item_attrs не совпадает по длине с item_ids: {len(microcat)} vs {n_items}"
        )

    # ---------- 2. Requests ----------
    req = _read_table(
        in_dir / "val_requests.parquet",
        [
            "request_id",
            "user_id",
            "anchor_item_id",
            "anchor_microcat_id",
            "anchor_region_id",
        ],
    )
    request_ids = req["request_id"]
    if args.limit_requests > 0:
        keep = slice(0, args.limit_requests)
        request_ids = request_ids[keep]
        for key in req:
            req[key] = req[key][keep]
    n_req = len(request_ids)
    req_index = {str(rid): i for i, rid in enumerate(request_ids)}
    user_ids_req = req["user_id"].astype(np.int64)
    anchor_ids_req = req["anchor_item_id"].astype(np.int64)
    anchor_mc = req["anchor_microcat_id"].astype(np.int64)
    anchor_reg = req["anchor_region_id"].astype(np.int64)

    # ---------- 3. Query vectors ----------
    print("[svd] building query vectors ...", flush=True)
    anchor_idx = _find_sorted(item_ids, anchor_ids_req)
    anchor_vec = np.zeros((n_req, item_emb.shape[1]), dtype=np.float32)
    valid_a = anchor_idx >= 0
    anchor_vec[valid_a] = item_emb[anchor_idx[valid_a]]
    # Нормируем только вектор anchor для сопоставимости весов с профилем истории;
    # сами item-эмбеддинги остаются raw при item_normalize="none".
    anchor_vec = _normalize_rows(anchor_vec)

    hist = _read_table(
        in_dir / "val_user_history.parquet",
        ["request_id", "item_id", args.history_weight_col],
    )
    hist_req_idx = _map_strings(hist["request_id"], req_index)
    hist_item_ids = hist["item_id"].astype(np.int64)
    hist_vocab_idx = _find_sorted(item_ids, hist_item_ids)
    hist_w = hist[args.history_weight_col].astype(np.float32)
    # положительные веса, не-hist строки запросов отбрасываем
    keep_hist = (hist_req_idx >= 0) & (hist_vocab_idx >= 0) & (hist_w > 0)
    hist_req_idx = hist_req_idx[keep_hist]
    hist_vocab_idx = hist_vocab_idx[keep_hist]
    hist_w = hist_w[keep_hist]
    del hist
    user_vec = np.zeros((n_req, item_emb.shape[1]), dtype=np.float32)
    chunk = 250_000
    for s in range(0, len(hist_req_idx), chunk):
        e = min(len(hist_req_idx), s + chunk)
        add = item_emb[hist_vocab_idx[s:e]] * hist_w[s:e, None]
        np.add.at(user_vec, hist_req_idx[s:e], add)
    del hist_req_idx, hist_vocab_idx, hist_w
    user_vec = _normalize_rows(user_vec)
    alpha = float(args.alpha_anchor)
    query = alpha * anchor_vec + (1.0 - alpha) * user_vec
    query = _normalize_rows(query)
    del anchor_vec, user_vec
    query_norm = np.linalg.norm(query, axis=1)
    print(
        f"[svd] queries={query.shape}, nonzero={int((query_norm > 0).sum())}, "
        f"anchor_in_vocab={float(valid_a.mean()):.4f} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    # ---------- 4. Exclusions (anchor + messaged) ----------
    messaged = _read_table(in_dir / "val_messaged.parquet", ["user_id", "item_id"])
    msg_user = messaged["user_id"].astype(np.int64)
    msg_item_all = messaged["item_id"].astype(np.int64)
    req_users_set = set(int(u) for u in user_ids_req)
    keep_req_u = np.fromiter((int(u) in req_users_set for u in msg_user), dtype=bool, count=len(msg_user))
    msg_item_map: dict[int, set[int]] = {}
    for u, it in zip(msg_user[keep_req_u].tolist(), msg_item_all[keep_req_u].tolist()):
        msg_item_map.setdefault(int(u), set()).add(int(it))
    msg_vocab = _find_sorted(item_ids, msg_item_all)
    keep_msg = msg_vocab >= 0
    msg_user = msg_user[keep_msg]
    msg_vocab = msg_vocab[keep_msg]
    # dict: user_id -> array of vocab indices (для пользователей запросов)
    order_msg = np.argsort(msg_user, kind="stable")
    msg_user_s = msg_user[order_msg]
    msg_vocab_s = msg_vocab[order_msg]
    uniq_u, start_u, count_u = np.unique(msg_user_s, return_index=True, return_counts=True)
    msg_map: dict[int, np.ndarray] = {}
    for u, s, c in zip(uniq_u, start_u, count_u):
        ui = int(u)
        if ui in req_users_set:
            msg_map[ui] = msg_vocab_s[s : s + c]
    del messaged, msg_user, msg_item_all, msg_vocab, msg_user_s, msg_vocab_s
    print(
        f"[svd] messaged users={len(msg_map)}, pairs={sum(len(v) for v in msg_map.values())} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )

    # ---------- 5. Group items by (microcat, region) ----------
    print("[svd] grouping items ...", flush=True)
    item_key = (microcat << 32) | (region & 0xFFFFFFFF)
    order = np.argsort(item_key, kind="stable")
    keys_sorted = item_key[order]
    uniq_keys, starts, counts = np.unique(keys_sorted, return_index=True, return_counts=True)
    key_to_gid = {int(k): g for g, k in enumerate(uniq_keys)}
    req_key = (anchor_mc << 32) | (anchor_reg & 0xFFFFFFFF)
    req_gid = np.fromiter(
        (key_to_gid.get(int(k), -1) for k in req_key), dtype=np.int64, count=n_req
    )
    reqs_by_gid: dict[int, list[int]] = {}
    for ri, gid in enumerate(req_gid):
        if gid >= 0:
            reqs_by_gid.setdefault(int(gid), []).append(ri)
    print(
        f"[svd] groups with requests={len(reqs_by_gid)} / {len(uniq_keys)} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )

    # ---------- 6. Retrieve top-K ----------
    top_k = int(args.top_k)
    retrieved = np.full((n_req, top_k), MISSING_ID, dtype=np.int32)
    score_dtype = np.float32
    k_dim = item_emb.shape[1]
    total_groups = len(reqs_by_gid)
    for gi, (gid, req_list) in enumerate(reqs_by_gid.items()):
        item_pos = order[starts[gid] : starts[gid] + counts[gid]]
        item_group_ids = item_ids[item_pos]
        emb_g = np.ascontiguousarray(item_emb[item_pos])  # (n_items_g, k)
        emb_g_t = np.ascontiguousarray(emb_g.T)
        n_items_g = len(item_pos)
        # ограничиваем размер батча ~256 МБ на матрицу скоров
        batch_size = max(1, int(256_000_000 / max(4 * n_items_g, 1)))
        for bs in range(0, len(req_list), batch_size):
            br = req_list[bs : bs + batch_size]
            q_batch = query[br]
            scores = q_batch @ emb_g_t  # (n_b, n_items_g)
            for local_row, ri in enumerate(br):
                row_scores = scores[local_row]
                # исключаем anchor
                ai = anchor_idx[ri]
                if ai >= 0:
                    pos = int(np.searchsorted(item_pos, ai))
                    if pos < n_items_g and item_pos[pos] == ai:
                        row_scores[pos] = EXCLUDE_SCORE
                # исключаем messaged пользователя
                for mi in msg_map.get(int(user_ids_req[ri]), ()):
                    pos = int(np.searchsorted(item_pos, mi))
                    if pos < n_items_g and item_pos[pos] == mi:
                        row_scores[pos] = EXCLUDE_SCORE
                if n_items_g <= top_k:
                    idx = np.argsort(-row_scores)
                else:
                    idx = np.argpartition(-row_scores, top_k)[:top_k]
                    idx = idx[np.argsort(-row_scores[idx])]
                idx = idx[row_scores[idx] > EXCLUDE_SCORE]
                retrieved[ri, : len(idx)] = item_group_ids[idx].astype(np.int32)
        if (gi + 1) % 200 == 0:
            print(
                f"[svd] retrieve groups {gi + 1}/{total_groups} ({time.time() - t0:.1f}s)",
                flush=True,
            )
    del item_emb
    gc.collect()
    print(f"[svd] retrieval done ({time.time() - t0:.1f}s)", flush=True)

    # ---------- 7. Metrics ----------
    targets = _read_table(in_dir / "val_targets.parquet", ["request_id", "target_item_id"])
    tgt_req = _map_strings(targets["request_id"], req_index)
    tgt_item = targets["target_item_id"].astype(np.int64)
    keep_t = tgt_req >= 0
    tgt_req = tgt_req[keep_t]
    tgt_item = tgt_item[keep_t]
    relevant: list[set[int]] = [set() for _ in range(n_req)]
    for ri, item in zip(tgt_req.tolist(), tgt_item.tolist()):
        relevant[ri].add(item)
    rel_count = np.array([len(s) for s in relevant], dtype=np.float64)
    print(
        f"[eval] requests={n_req}, targets={sum(len(s) for s in relevant)}, "
        f"requests_with_targets={(rel_count > 0).sum()} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    existing = _read_table(
        in_dir / "val_existing_pool.parquet", ["request_id", "item_id", "rel"]
    )
    ex_req = _map_strings(existing["request_id"], req_index)
    ex_item = existing["item_id"].astype(np.int64)
    ex_rel = existing["rel"].astype(np.int8)
    keep_e = ex_req >= 0
    ex_req = ex_req[keep_e]
    ex_item = ex_item[keep_e]
    ex_rel = ex_rel[keep_e]
    exist_hits = np.zeros(n_req, dtype=np.float64)
    np.add.at(exist_hits, ex_req, ex_rel)
    exist_cov = np.zeros(n_req, dtype=bool)
    exist_cov[ex_req[ex_rel > 0]] = True
    exist_item_sets: list[set[int]] = [set() for _ in range(n_req)]
    for ri, item in zip(ex_req.tolist(), ex_item.tolist()):
        exist_item_sets[ri].add(item)
    del existing, ex_req, ex_item, ex_rel

    def recall_from_items(items_matrix: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        hits = np.zeros(n_req, dtype=np.float64)
        cover = np.zeros(n_req, dtype=bool)
        for ri in range(n_req):
            rel = relevant[ri]
            if not rel:
                continue
            row = items_matrix[ri, :k]
            cnt = 0
            for item in row:
                if int(item) == MISSING_ID:
                    break
                if int(item) in rel:
                    cnt += 1
            hits[ri] = cnt
            cover[ri] = cnt > 0
        rec = hits / np.maximum(rel_count, 1.0)
        return rec, cover

    svd_recalls: dict[str, dict[str, float]] = {}
    svd_cov100 = None
    for k in (100, 200, 300):
        if k > top_k:
            continue
        rec_k, cov_k = recall_from_items(retrieved, k)
        svd_recalls[str(k)] = {
            "recall_mean_positive": float(rec_k.mean()),
            "coverage": float(cov_k.mean()),
        }
        if k == 100:
            svd_recall100, svd_cov100 = rec_k, cov_k

    exist_recall = exist_hits / np.maximum(rel_count, 1.0)
    union_cov = exist_cov | svd_cov100
    # объединённый пул (existing top-100 ∪ SVD top-100), без ограничения на 100
    union_hits = exist_hits.copy()
    new_target_hits = np.zeros(n_req, dtype=np.float64)
    for ri in range(n_req):
        rel = relevant[ri]
        if not rel:
            continue
        seen = exist_item_sets[ri]
        row = retrieved[ri, :100]
        extra = set()
        for item in row:
            if int(item) == MISSING_ID:
                break
            it = int(item)
            if it in rel and it not in seen:
                extra.add(it)
        new_target_hits[ri] = len(extra)
        union_hits[ri] = min(rel_count[ri], union_hits[ri] + len(extra))
    union_recall = union_hits / np.maximum(rel_count, 1.0)
    missing_exist = ~exist_cov
    incremental_coverage = float((svd_cov100 & missing_exist).sum() / max(missing_exist.sum(), 1))

    # violations check: anchor не в списке, item в словаре/каталоге, messaged не рекомендован.
    viol_anchor = 0
    viol_messaged = 0
    for ri in range(n_req):
        row_items = [int(x) for x in retrieved[ri] if int(x) != MISSING_ID]
        row_set = set(row_items)
        if int(anchor_ids_req[ri]) in row_set:
            viol_anchor += 1
        msgs = msg_item_map.get(int(user_ids_req[ri]))
        if msgs is not None and row_set.intersection(msgs):
            viol_messaged += 1
    all_ret = retrieved[retrieved != MISSING_ID]
    in_vocab = bool((_find_sorted(item_ids, all_ret.astype(np.int64)) >= 0).all())
    violations = viol_anchor + viol_messaged + (0 if in_vocab else 999999)

    ndcg_boot = _paired_bootstrap_diff(
        union_cov.astype(np.float64),
        exist_cov.astype(np.float64),
        n_samples=int(args.bootstrap_samples),
        seed=int(args.bootstrap_seed),
    )
    recall_boot = _paired_bootstrap_diff(
        union_recall,
        exist_recall,
        n_samples=int(args.bootstrap_samples),
        seed=int(args.bootstrap_seed),
    )
    svd_cov_boot = _paired_bootstrap_diff(
        svd_cov100.astype(np.float64),
        np.zeros(n_req, dtype=np.float64),
        n_samples=int(args.bootstrap_samples),
        seed=int(args.bootstrap_seed),
    )

    results = {
        "experiment_id": str(args.experiment_id),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": vars(args),
        "split": {
            "n_requests": int(n_req),
            "n_targets": int(sum(len(s) for s in relevant)),
            "n_requests_with_targets": int((rel_count > 0).sum()),
        },
        "svd": {
            "rank": int(args.rank),
            "n_iter": int(args.n_iter),
            "explained_variance_ratio_sum": explained,
            "matrix_shape": [int(n_users), int(n_items)],
            "matrix_nnz": matrix_nnz,
            "anchor_in_vocab_frac": float(valid_a.mean()),
            "queries_nonzero": int((query_norm > 0).sum()),
        },
        "metrics": {
            "existing_recall_at_100_mean_positive": float(exist_recall.mean()),
            "existing_coverage_at_100": float(exist_cov.mean()),
            "svd_recall_at_100_mean_positive": float(svd_recall100.mean()),
            "svd_coverage_at_100": float(svd_cov100.mean()),
            "svd_recalls": svd_recalls,
            "union_coverage_at_100": float(union_cov.mean()),
            "union_recall_combined_pool": float(union_recall.mean()),
            "incremental_coverage_noncovered": incremental_coverage,
            "incremental_requests_covered": int((svd_cov100 & missing_exist).sum()),
            "missing_existing_requests": int(missing_exist.sum()),
            "new_targets_found": int(new_target_hits.sum()),
            "total_targets": int(rel_count.sum()),
            "violations": int(violations),
            "violations_anchor": int(viol_anchor),
            "violations_messaged": int(viol_messaged),
            "items_in_vocab": bool(in_vocab),
        },
        "comparison_union_coverage": ndcg_boot,
        "comparison_union_recall": recall_boot,
        "svd_coverage_vs_zero": svd_cov_boot,
        "elapsed_s": float(time.time() - t0),
    }
    # сохраняем результаты и retrieved
    (out_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        out_dir / f"svd_top{top_k}.npz",
        request_ids=np.asarray(request_ids, dtype=object),
        items=retrieved,
    )
    per_query = pa.table(
        {
            "request_id": pa.array(request_ids),
            "svd_recall100": svd_recall100,
            "svd_cov100": svd_cov100,
            "existing_recall100": exist_recall,
            "existing_cov": exist_cov,
            "union_cov": union_cov,
            "union_recall": union_recall,
        }
    )
    pq.write_table(per_query, out_dir / "per_query.parquet", compression="zstd")
    print(json.dumps(results["metrics"], ensure_ascii=False, indent=2), flush=True)
    print(f"[svd] done in {time.time() - t0:.1f}s; results: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
