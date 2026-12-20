#!/usr/bin/env python3
"""H-046: OOF-обучение на валидационной отсечке + нескольких ранних отсечках.

Для каждого фолда `T0=-96ч` к train-строкам (из `build_folds_and_samples`)
добавляются train-строки ранних кэшей (негативы до 50 на запрос, seed 42).
Модели и гиперпараметры берутся из `ranker.models`; `--only-model` позволяет
обучать модели параллельно на разных узлах кластера.

Пример:
  python tools/cluster_multicutoff_oof.py \
    --config configs/E-20261219-multicutoff/config.py --only-model cat_yetirank
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

from avito_i2i.core.config import load_config  # noqa: E402
from cluster_eval_lib import (  # noqa: E402
    build_folds_and_samples,
    compare_with_baseline,
    compute_per_query_metrics,
    load_pool,
    summarize_metrics,
)


def _resolve(value: str) -> Path:
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else ROOT / p


def _sample_extra_pool_meta(pool, *, max_neg: int, seed: int):
    """Оставить все запросы с positive и случайно проредить негативы до max_neg.

    Возвращает X, y, group_sizes, user_ids (по строкам), qidx (по строкам) —
    метаданные нужны, чтобы исключать пользователей валидационного фолда при
    multi-cutoff обучении (строгий user-GroupKFold).
    """
    y = np.asarray(pool.rel, dtype=np.int32)
    q = np.asarray(pool.qidx, dtype=np.int64)
    pos_q = np.unique(q[y == 1])
    if pos_q.size == 0:
        raise RuntimeError("В extra-кэше нет положительных строк")
    keep_q = np.isin(q, pos_q)
    idx = np.flatnonzero(keep_q)
    y_k = y[idx]
    q_k = q[idx]
    n_queries = int(pos_q.size)
    n_neg = int(np.sum(y_k == 0))
    neg_mean = max(n_neg / max(n_queries, 1), 1.0)
    neg_prob = min(1.0, float(max_neg) / neg_mean)
    rng = np.random.default_rng(seed)
    rnd = rng.random(len(idx))
    mask = (y_k == 1) | (rnd < neg_prob)
    idx = idx[mask]
    y_k = y_k[mask]
    q_k = q_k[mask]
    order = np.argsort(q_k, kind="stable")
    idx = idx[order]
    y_k = y_k[order]
    q_k = q_k[order]
    user_k = np.asarray(pool.user_id, dtype=np.int64)[idx]
    _, group_sizes = np.unique(q_k, return_counts=True)
    X_s = np.ascontiguousarray(pool.X[idx], dtype=np.float32)
    return X_s, y_k.astype(np.int32), group_sizes.astype(np.int32), user_k, q_k


def _sample_extra_pool(pool, *, max_neg: int, seed: int):
    """Backward-compatible обёртка без user/qidx метаданных."""
    X_s, y_k, group_sizes, _, _ = _sample_extra_pool_meta(
        pool, max_neg=max_neg, seed=seed
    )
    return X_s, y_k, group_sizes


def _train_lightgbm(X: np.ndarray, y: np.ndarray, group_sizes: np.ndarray, spec: dict, *, n_jobs: int, k_ndcg: int = 10):
    import lightgbm as lgb

    objective = str(spec["objective"])
    if objective == "lambdarank":
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [k_ndcg],
            "label_gain": [0, 1],
        }
    elif objective == "binary":
        params = {"objective": "binary", "metric": "binary_logloss"}
    else:
        params = {"objective": objective}
    params.update(
        {
            "learning_rate": float(spec.get("learning_rate", 0.04)),
            "num_leaves": int(spec.get("num_leaves", 63)),
            "min_child_samples": int(spec.get("min_child_samples", 50)),
            "subsample": float(spec.get("subsample", 0.8)),
            "subsample_freq": 1,
            "colsample_bytree": float(spec.get("colsample_bytree", 0.8)),
            "n_jobs": n_jobs,
            "verbosity": -1,
            "seed": int(spec.get("seed", 42)),
        }
    )
    if objective == "lambdarank":
        dtrain = lgb.Dataset(X, label=y, group=group_sizes, free_raw_data=True)
    else:
        dtrain = lgb.Dataset(X, label=y, free_raw_data=True)
    return lgb.train(params, dtrain, num_boost_round=int(spec["num_boost_round"]))


def _train_catboost(X: np.ndarray, y: np.ndarray, group_ids: np.ndarray, spec: dict, *, n_jobs: int):
    from catboost import CatBoostClassifier, CatBoostRanker

    objective = str(spec["objective"])
    loss_map = {
        "yetirank": "YetiRank",
        "yetirankpairwise": "YetiRankPairwise",
        "querysoftmax": "QuerySoftMax",
        "pairlogit": "PairLogit",
        "pairlogitpairwise": "PairLogitPairwise",
    }
    common = dict(
        iterations=int(spec["num_boost_round"]),
        learning_rate=float(spec.get("learning_rate", 0.05)),
        depth=int(spec.get("depth", 6)),
        l2_leaf_reg=float(spec.get("l2_leaf_reg", 5.0)),
        random_seed=int(spec.get("seed", 44)),
        thread_count=n_jobs,
        allow_writing_files=False,
        verbose=False,
        bootstrap_type="Bernoulli",
        subsample=float(spec.get("subsample", 0.8)),
        rsm=float(spec.get("rsm", spec.get("colsample_bytree", 0.8))),
        border_count=int(spec.get("border_count", 127)),
    )
    if objective == "binary":
        model = CatBoostClassifier(loss_function="Logloss", eval_metric="Logloss", **common)
        model.fit(X, y)
    else:
        cat_loss = loss_map[objective]
        model = CatBoostRanker(loss_function=cat_loss, **common)
        model.fit(X, y, group_id=group_ids)
    return model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--only-model", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.time()
    cfg = load_config(args.config)
    mc = cfg["multicutoff"]
    ranker = cfg["ranker"]
    n_folds = int(mc.get("n_folds", 5))
    max_neg = int(mc.get("max_negatives_per_request", 50))
    seed = int(mc.get("seed", 42))
    n_jobs = int(args.n_jobs or cfg.get("run", {}).get("n_jobs", 16))
    if args.smoke:
        n_folds = 2
        max_neg = 5

    val_cache = _resolve(mc["val_cache"])
    val_meta = _resolve(mc["val_meta"])
    val_requests = _resolve(mc["val_requests"])
    val_targets = _resolve(mc["val_targets"])
    baseline = _resolve(mc["baseline_per_query"]) if mc.get("baseline_per_query") else None
    out_base = _resolve(args.out_dir or mc.get("output_dir", "artifacts/cluster_runs/E-20261219-multicutoff"))

    print(f"[mc] val_cache={val_cache} folds={n_folds} max_neg={max_neg} n_jobs={n_jobs}", flush=True)
    val_pool = load_pool(val_cache, meta_path=val_meta)
    print(
        f"[mc] val pool={val_pool.nrows} rows, queries={val_pool.nq}, features={len(val_pool.feature_cols)} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )
    fold_arr, fold_samples = build_folds_and_samples(
        val_pool,
        val_requests,
        n_folds=n_folds,
        max_neg=max_neg,
        seed=seed,
    )
    print(f"[mc] folds built ({time.time() - t0:.1f}s)", flush=True)

    # Загружаем и сэмплируем ранние отсечки один раз (одинаково для всех фолдов),
    # но с user_id/qidx, чтобы в каждом фолде исключить пользователей val-фолда
    # (строгий user-GroupKFold без пересечения пользователей).
    extra_chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    cutoffs = [int(x) for x in mc.get("train_cutoffs", [])]
    for j, h in enumerate(cutoffs):
        spec = mc["train_caches"][h]
        p = load_pool(_resolve(spec["cache"]), meta_path=_resolve(spec["meta"]))
        if list(p.feature_cols) != list(val_pool.feature_cols):
            raise SystemExit(f"feature_cols cutoff {h} не совпадают с val")
        X_s, y_s, gs_s, user_s, q_s = _sample_extra_pool_meta(
            p, max_neg=max_neg, seed=seed + 1000 + j
        )
        print(
            f"[mc] extra cutoff {h}: rows={len(y_s)} groups={len(gs_s)} "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )
        extra_chunks.append((X_s, y_s, user_s, q_s))
        del p

    models = list(ranker.get("models", []))
    if args.only_model:
        wanted = {x.strip() for x in str(args.only_model).split(",") if x.strip()}
        models = [m for m in models if str(m.get("name")) in wanted]
        if not models:
            raise SystemExit(f"--only-model={args.only_model!r}: нет такой модели")
    if not models:
        raise SystemExit("Пустой список моделей")

    val_X = val_pool.X
    qidx_all = val_pool.qidx

    for spec in models:
        name = str(spec["name"])
        library = str(spec.get("library", "lightgbm")).lower()
        out_dir = out_base if args.only_model else out_base / name
        out_dir.mkdir(parents=True, exist_ok=True)
        oof = np.zeros(val_pool.nrows, dtype=np.float32)
        ts_model = time.time()
        for fold in range(n_folds):
            tf = time.time()
            tr_idx, tr_y, tr_q, base_group_sizes, va_idx = fold_samples[fold]
            base_X = np.ascontiguousarray(val_X[tr_idx], dtype=np.float32)
            if extra_chunks:
                val_users_fold = np.unique(
                    np.asarray(val_pool.user_id[fold_arr == fold], dtype=np.int64)
                )
                extra_Xs_fold: list[np.ndarray] = []
                extra_ys_fold: list[np.ndarray] = []
                extra_gs_fold: list[np.ndarray] = []
                for X_e, y_e, user_e, q_e in extra_chunks:
                    keep = ~np.isin(user_e, val_users_fold)
                    if not keep.any():
                        continue
                    y_k = y_e[keep]
                    q_k = q_e[keep]
                    # Строки отсортированы по qidx; keep сохраняет порядок групп.
                    _, gs_k = np.unique(q_k, return_counts=True)
                    extra_Xs_fold.append(np.ascontiguousarray(X_e[keep], dtype=np.float32))
                    extra_ys_fold.append(y_k)
                    extra_gs_fold.append(gs_k.astype(np.int32))
                if extra_Xs_fold:
                    X_tr = np.concatenate([base_X] + extra_Xs_fold, axis=0)
                    y_tr = np.concatenate([tr_y] + extra_ys_fold, axis=0)
                    group_sizes = np.concatenate(
                        [base_group_sizes] + extra_gs_fold, axis=0
                    )
                    del extra_Xs_fold, extra_ys_fold, extra_gs_fold
                else:
                    X_tr = base_X
                    y_tr = tr_y
                    group_sizes = base_group_sizes
            else:
                X_tr = base_X
                y_tr = tr_y
                group_sizes = base_group_sizes
            group_ids = np.repeat(
                np.arange(len(group_sizes), dtype=np.int64), group_sizes
            )
            print(
                f"[mc] {name} fold {fold}: train_rows={len(y_tr)} groups={len(group_sizes)} "
                f"val_rows={len(va_idx)} ({time.time() - tf:.1f}s load)",
                flush=True,
            )
            if library == "lightgbm":
                model = _train_lightgbm(
                    X_tr, y_tr, group_sizes, spec, n_jobs=n_jobs
                )
            elif library == "catboost":
                model = _train_catboost(
                    X_tr, y_tr, group_ids, spec, n_jobs=n_jobs
                )
            else:
                raise SystemExit(f"Неизвестная библиотека {library!r}")
            pred = np.asarray(model.predict(val_X[va_idx]), dtype=np.float32).reshape(-1)
            oof[va_idx] = pred
            del X_tr, y_tr, group_sizes, group_ids, base_X, model
            print(
                f"[mc] {name} fold {fold} done ({time.time() - tf:.1f}s total)",
                flush=True,
            )
        np.savez_compressed(out_dir / "oof_scores.npz", **{name: oof})
        pq = compute_per_query_metrics(val_pool, val_targets, val_requests, oof)
        summary = summarize_metrics(pq)
        res = {
            "experiment_id": cfg.get("experiment", {}).get("id"),
            "model": name,
            "summary": summary,
            "elapsed_s": float(time.time() - ts_model),
        }
        if baseline is not None and baseline.exists():
            res["comparison_vs_baseline"] = compare_with_baseline(
                pq,
                baseline,
                bootstrap_samples=int(mc.get("bootstrap_samples", 2000)),
                bootstrap_seed=int(mc.get("bootstrap_seed", 42)),
            )
        (out_dir / "results.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"[mc] model {name}: NDCG={summary['ndcg_at_10_mean_positive']:.6f}, "
            f"Recall={summary['recall_at_100_mean_positive']:.6f} "
            f"({time.time() - ts_model:.1f}s)",
            flush=True,
        )
    print(f"[mc] done in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
