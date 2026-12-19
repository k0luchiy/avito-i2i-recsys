#!/usr/bin/env python3
"""OOF-оценка GBDT-ансамбля (LightGBM/CatBoost) на кластере без polars.

Использует готовый `pool_v3.parquet` (qidx, user_id, item_id, rel + 94
признака), те же user-GroupKFold фолды и подвыборку негативов, что в
`tools/evaluate_ranker.py`, и z-score blend внутри запроса.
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

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402

from avito_i2i.core.config import load_config  # noqa: E402
from cluster_eval_lib import (  # noqa: E402
    build_folds_and_samples,
    compare_with_baseline,
    compute_per_query_metrics,
    load_pool,
    save_per_query,
    summarize_metrics,
)


def _fit_lightgbm(
    X: np.ndarray,
    y: np.ndarray,
    fold_samples: dict,
    spec: dict,
    *,
    n_folds: int,
    n_jobs: int,
    k_ndcg: int = 10,
) -> np.ndarray:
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
    name = str(spec["name"])
    rounds = int(spec["num_boost_round"])
    oof = np.zeros(len(y), dtype=np.float32)
    for fold in range(n_folds):
        t0 = time.time()
        tr_idx, tr_y, tr_q, group_sizes, va_idx = fold_samples[fold]
        if objective == "lambdarank":
            dtrain = lgb.Dataset(X[tr_idx], label=tr_y, group=group_sizes, free_raw_data=True)
        else:
            dtrain = lgb.Dataset(X[tr_idx], label=tr_y, free_raw_data=True)
        model = lgb.train(params, dtrain, num_boost_round=rounds)
        oof[va_idx] = model.predict(X[va_idx]).astype(np.float32)
        print(
            f"[gbdt] {name} fold {fold}: rows={len(tr_idx)}, groups={len(group_sizes)}, "
            f"val={len(va_idx)} ({time.time() - t0:.1f}s)",
            flush=True,
        )
    return oof


def _fit_catboost(
    X: np.ndarray,
    y: np.ndarray,
    fold_samples: dict,
    spec: dict,
    *,
    n_folds: int,
    n_jobs: int,
) -> np.ndarray:
    from catboost import CatBoostClassifier, CatBoostRanker

    objective = str(spec["objective"])
    loss_map = {
        "yetirank": "YetiRank",
        "yetirankpairwise": "YetiRankPairwise",
        "querysoftmax": "QuerySoftMax",
        "pairlogit": "PairLogit",
        "pairlogitpairwise": "PairLogitPairwise",
    }
    if objective == "binary":
        catboost_loss = "Logloss"
    elif objective in loss_map:
        catboost_loss = loss_map[objective]
    else:
        raise SystemExit(f"Неизвестная CatBoost-цель: {objective!r}")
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
    name = str(spec["name"])
    oof = np.zeros(len(y), dtype=np.float32)
    for fold in range(n_folds):
        t0 = time.time()
        tr_idx, tr_y, tr_q, group_sizes, va_idx = fold_samples[fold]
        if objective == "binary":
            model = CatBoostClassifier(loss_function=catboost_loss, eval_metric="Logloss", **common)
            model.fit(X[tr_idx], tr_y)
            pred = model.predict_proba(X[va_idx])[:, 1]
        else:
            model = CatBoostRanker(loss_function=catboost_loss, **common)
            model.fit(X[tr_idx], tr_y, group_id=tr_q)
            pred = model.predict(X[va_idx])
        oof[va_idx] = np.asarray(pred, dtype=np.float32).reshape(-1)
        print(
            f"[gbdt] {name} fold {fold}: rows={len(tr_idx)}, groups={len(group_sizes)}, "
            f"val={len(va_idx)} ({time.time() - t0:.1f}s)",
            flush=True,
        )
    return oof


def _zscore_blend(qidx: np.ndarray, scores: dict[str, np.ndarray], weights: list[float] | None) -> np.ndarray:
    names = list(scores.keys())
    if len(names) == 1:
        return scores[names[0]].astype(np.float32)
    if weights is None or len(weights) != len(names):
        weights = [1.0] * len(names)
    counts = np.bincount(qidx)
    z_sum = np.zeros(len(qidx), dtype=np.float64)
    for name, weight in zip(names, weights):
        sc64 = scores[name].astype(np.float64)
        mean = np.bincount(qidx, weights=sc64) / np.maximum(counts, 1)
        var = (
            np.bincount(qidx, weights=sc64 * sc64) / np.maximum(counts, 1)
            - mean * mean
        )
        std = np.sqrt(np.maximum(var, 1e-12))
        z_sum += float(weight) * (sc64 - mean[qidx]) / std[qidx]
    return (z_sum / max(sum(float(w) for w in weights), 1e-12)).astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--meta", default=None)
    parser.add_argument("--val-requests", default=None)
    parser.add_argument("--val-targets", default=None)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--max-neg", type=int, default=None)
    parser.add_argument("--only-model", default=None, help="обучить только одну модель из config.ranker.models")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.time()
    cfg = load_config(args.config)
    paths_cfg = cfg.get("paths", {})
    run_cfg = cfg.get("run", {})
    ranker_cfg = cfg["ranker"]

    def resolve(value: str | None, key: str, default: str) -> Path:
        p = Path(value or paths_cfg.get(key, default))
        return p if p.is_absolute() else ROOT / p

    cache_path = resolve(
        args.cache, "cache", "artifacts/cluster_cache/pool_v3.parquet"
    )
    meta_path = resolve(args.meta, "meta", str(cache_path) + ".meta.json")
    val_requests = resolve(
        args.val_requests, "val_requests", "artifacts/cluster_upload/val_requests.parquet"
    )
    val_targets = resolve(
        args.val_targets, "val_targets", "artifacts/cluster_upload/val_targets.parquet"
    )
    baseline = resolve(
        args.baseline, "baseline_per_query", "artifacts/cluster_cache/per_query.parquet"
    )
    out_dir = resolve(
        args.out_dir, "output_dir", "artifacts/cluster_runs/E-20261217-full-negatives"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    n_folds = 2 if args.smoke else int(run_cfg.get("n_folds", 5))
    max_neg = (
        int(args.max_neg)
        if args.max_neg is not None
        else int(run_cfg.get("max_negatives_per_request", 100000))
    )
    n_jobs = int(args.n_jobs or run_cfg.get("n_jobs", 12))
    seed = int(run_cfg.get("seed", 42))
    bootstrap_samples = int(run_cfg.get("bootstrap_samples", 2000))
    bootstrap_seed = int(run_cfg.get("bootstrap_seed", 42))
    models = list(ranker_cfg["models"])
    if args.smoke:
        models = [dict(m, num_boost_round=5) for m in models[:2]]
    if args.only_model:
        wanted = {x.strip() for x in str(args.only_model).split(",") if x.strip()}
        models = [m for m in models if str(m["name"]) in wanted]
        if not models:
            raise SystemExit(f"--only-model={args.only_model!r}: нет такой модели в config.ranker.models")
    blend_weights = ranker_cfg.get("blend", {}).get("weights")
    if args.smoke:
        blend_weights = None

    print(
        f"[gbdt] cache={cache_path} folds={n_folds} max_neg={max_neg} jobs={n_jobs} "
        f"models={[m['name'] for m in models]} smoke={args.smoke}",
        flush=True,
    )
    pool = load_pool(cache_path, meta_path=meta_path)
    feature_cols = list(pool.feature_cols)
    fold_arr, fold_samples = build_folds_and_samples(
        pool, val_requests, n_folds=n_folds, max_neg=max_neg, seed=seed
    )
    print(
        f"[gbdt] pool={pool.nrows} rows, queries={pool.nq}, features={len(feature_cols)} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )
    # диагностика размера обучающей выборки на первом фолде
    tr_idx0 = fold_samples[0][0]
    print(f"[gbdt] fold0 train_rows={len(tr_idx0)}", flush=True)

    X = pool.X
    y = pool.rel
    oofs: dict[str, np.ndarray] = {}
    model_metrics: dict[str, dict] = {}
    for spec in models:
        name = str(spec["name"])
        library = str(spec.get("library", "lightgbm")).lower()
        ts = time.time()
        if library == "lightgbm":
            oof = _fit_lightgbm(
                X, y, fold_samples, spec, n_folds=n_folds, n_jobs=n_jobs
            )
        elif library == "catboost":
            oof = _fit_catboost(
                X, y, fold_samples, spec, n_folds=n_folds, n_jobs=n_jobs
            )
        else:
            raise SystemExit(f"Неизвестная библиотека {library!r}")
        oofs[name] = oof
        pq_metrics = compute_per_query_metrics(pool, val_targets, val_requests, oof)
        model_metrics[name] = {
            "summary": summarize_metrics(pq_metrics),
            "comparison_vs_baseline": compare_with_baseline(
                pq_metrics,
                baseline,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed,
            ),
            "elapsed_s": float(time.time() - ts),
        }
        print(
            f"[gbdt] model {name}: NDCG={model_metrics[name]['summary']['ndcg_at_10_mean_positive']:.6f}, "
            f"Recall={model_metrics[name]['summary']['recall_at_100_mean_positive']:.6f} "
            f"({time.time() - ts:.1f}s)",
            flush=True,
        )

    blend = _zscore_blend(pool.qidx, oofs, blend_weights)
    pq_blend = compute_per_query_metrics(pool, val_targets, val_requests, blend)
    blend_summary = summarize_metrics(pq_blend)
    blend_comparison = compare_with_baseline(
        pq_blend,
        baseline,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
    )
    results = {
        "experiment_id": cfg.get("experiment", {}).get("id", "cluster-gbdt"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "cache": str(cache_path),
            "n_folds": n_folds,
            "max_neg": max_neg,
            "seed": seed,
            "n_jobs": n_jobs,
            "smoke": bool(args.smoke),
            "models": models,
            "blend": ranker_cfg.get("blend", {"kind": "zscore_avg"}),
        },
        "pool_rows": int(pool.nrows),
        "n_queries": int(pool.nq),
        "feature_cols": len(feature_cols),
        "model_metrics": model_metrics,
        "blend": {
            "summary": blend_summary,
            "comparison_vs_baseline": blend_comparison,
        },
        "elapsed_s": float(time.time() - t0),
    }
    save_per_query(pq_blend, out_dir / "per_query_blend.parquet")
    np.savez_compressed(out_dir / "oof_scores.npz", **oofs, blend=blend)
    (out_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[gbdt] blend: NDCG={blend_summary['ndcg_at_10_mean_positive']:.6f}, "
        f"Recall={blend_summary['recall_at_100_mean_positive']:.6f}, "
        f"delta={blend_comparison['ndcg']['mean_diff']:+.6f} "
        f"CI=[{blend_comparison['ndcg']['ci_low']:+.6f}, {blend_comparison['ndcg']['ci_high']:+.6f}]; "
        f"done {time.time() - t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
