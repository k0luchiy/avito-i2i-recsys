#!/usr/bin/env python3
"""H-028: мета-стекинг OOF-скоров сильных моделей H-019 + контекст запроса."""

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
import pyarrow.parquet as pq  # noqa: E402

from avito_i2i.core.config import load_config  # noqa: E402
from cluster_eval_lib import (  # noqa: E402
    Pool,
    build_folds_and_samples,
    compare_per_query,
    compare_with_baseline,
    compute_per_query_metrics,
    save_per_query,
    summarize_metrics,
    within_query_percentile,
)


def _load_minimal_pool(cache_path: Path, context_cols: list[str]) -> tuple[Pool, dict[str, np.ndarray]]:
    cols = ["qidx", "user_id", "item_id", "rel"] + context_cols
    t = pq.read_table(cache_path, columns=cols)
    n = t.num_rows
    pool = Pool(
        qidx=t["qidx"].to_numpy(zero_copy_only=False),
        user_id=t["user_id"].to_numpy(zero_copy_only=False),
        item_id=t["item_id"].to_numpy(zero_copy_only=False),
        rel=t["rel"].to_numpy(zero_copy_only=False),
        X=np.empty((n, 0), dtype=np.float32),
        feature_cols=[],
    )
    ctx = {
        c: np.asarray(t[c].to_numpy(zero_copy_only=False), dtype=np.float32)
        for c in context_cols
    }
    return pool, ctx


def _zscore_blend(qidx: np.ndarray, scores: dict[str, np.ndarray]) -> np.ndarray:
    names = list(scores.keys())
    counts = np.bincount(qidx)
    z_sum = np.zeros(len(qidx), dtype=np.float64)
    for name in names:
        sc64 = scores[name].astype(np.float64)
        mean = np.bincount(qidx, weights=sc64) / np.maximum(counts, 1)
        var = (
            np.bincount(qidx, weights=sc64 * sc64) / np.maximum(counts, 1)
            - mean * mean
        )
        std = np.sqrt(np.maximum(var, 1e-12))
        z_sum += (sc64 - mean[qidx]) / std[qidx]
    return (z_sum / len(names)).astype(np.float32)


def _train_meta(
    X: np.ndarray,
    y: np.ndarray,
    fold_samples: dict,
    spec: dict,
    *,
    n_folds: int,
    n_jobs: int,
    seed: int,
) -> np.ndarray:
    objective = str(spec["objective"])
    if objective == "lambdarank":
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [10],
            "label_gain": [0, 1],
        }
    else:
        params = {"objective": "binary", "metric": "binary_logloss"}
    params.update(
        {
            "learning_rate": float(spec.get("lr", 0.03)),
            "num_leaves": int(spec.get("leaves", 31)),
            "min_child_samples": 50,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 5.0,
            "n_jobs": n_jobs,
            "verbosity": -1,
            "seed": seed,
        }
    )
    oof = np.zeros(len(y), dtype=np.float32)
    for fold in range(n_folds):
        tr_idx, tr_y, tr_q, group_sizes, va_idx = fold_samples[fold]
        if objective == "lambdarank":
            dtrain = lgb.Dataset(X[tr_idx], label=tr_y, group=group_sizes, free_raw_data=True)
        else:
            dtrain = lgb.Dataset(X[tr_idx], label=tr_y, free_raw_data=True)
        model = lgb.train(params, dtrain, num_boost_round=int(spec["rounds"]))
        oof[va_idx] = model.predict(X[va_idx]).astype(np.float32)
    return oof


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args(argv)

    t0 = time.time()
    cfg = load_config(args.config)
    exp = cfg.get("experiment", {})
    paths_cfg = cfg["paths"]
    run_cfg = cfg["run"]

    def resolve(key: str) -> Path:
        p = Path(paths_cfg[key])
        return p if p.is_absolute() else ROOT / p

    n_folds = int(run_cfg.get("n_folds", 5))
    max_neg = int(run_cfg.get("max_negatives_per_request", 50))
    n_jobs = int(args.n_jobs or run_cfg.get("n_jobs", 12))
    seed = int(run_cfg.get("seed", 42))
    bootstrap_samples = int(run_cfg.get("bootstrap_samples", 2000))
    bootstrap_seed = int(run_cfg.get("bootstrap_seed", 42))
    context_cols = list(cfg["context_cols"])
    base_names = list(cfg["base_models"])

    out_dir = resolve("output_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[h028] cache={resolve('cache')} folds={n_folds} jobs={n_jobs}", flush=True)
    pool, ctx = _load_minimal_pool(resolve("cache"), context_cols)
    zbase = np.load(resolve("base_oof"))
    print(f"[h028] pool={pool.nrows} queries={pool.nq} ({time.time() - t0:.1f}s)", flush=True)

    base_scores = {name: np.asarray(zbase[name], dtype=np.float32) for name in base_names}
    pct_blocks = [within_query_percentile(pool, base_scores[name]).astype(np.float32) for name in base_names]
    pct_names = [f"{name}_pct" for name in base_names]
    meta_blocks = pct_blocks + [ctx[c] for c in context_cols]
    X_meta = np.column_stack(meta_blocks).astype(np.float32)
    meta_feature_cols = pct_names + context_cols
    print(f"[h028] meta features={len(meta_feature_cols)} ({time.time() - t0:.1f}s)", flush=True)

    eq_blend = _zscore_blend(pool.qidx, base_scores)
    pq_eq = compute_per_query_metrics(
        pool, resolve("val_targets"), resolve("val_requests"), eq_blend
    )
    eq_metrics = {
        "summary": summarize_metrics(pq_eq),
        "comparison_vs_baseline": compare_with_baseline(
            pq_eq,
            resolve("baseline_per_query"),
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
        ),
    }
    print(
        f"[h028] equal zscore base blend: NDCG={eq_metrics['summary']['ndcg_at_10_mean_positive']:.6f}",
        flush=True,
    )

    fold_arr, fold_samples = build_folds_and_samples(
        pool, resolve("val_requests"), n_folds=n_folds, max_neg=max_neg, seed=seed
    )
    y = pool.rel
    meta_oof: dict[str, np.ndarray] = {}
    meta_metrics: dict[str, dict] = {}
    for spec in cfg["meta_models"]:
        name = str(spec["name"])
        ts = time.time()
        oof = _train_meta(
            X_meta,
            y,
            fold_samples,
            spec,
            n_folds=n_folds,
            n_jobs=n_jobs,
            seed=seed + 100,
        )
        meta_oof[name] = oof
        pq_m = compute_per_query_metrics(
            pool, resolve("val_targets"), resolve("val_requests"), oof
        )
        meta_metrics[name] = {
            "summary": summarize_metrics(pq_m),
            "comparison_vs_baseline": compare_with_baseline(
                pq_m,
                resolve("baseline_per_query"),
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed,
            ),
            "comparison_vs_equal_blend": compare_per_query(
                pq_m,
                pq_eq,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed,
            ),
            "elapsed_s": float(time.time() - ts),
        }
        print(
            f"[h028] {name}: NDCG={meta_metrics[name]['summary']['ndcg_at_10_mean_positive']:.6f}, "
            f"delta_base={meta_metrics[name]['comparison_vs_baseline']['ndcg']['mean_diff']:+.6f} "
            f"CI=[{meta_metrics[name]['comparison_vs_baseline']['ndcg']['ci_low']:+.6f}, "
            f"{meta_metrics[name]['comparison_vs_baseline']['ndcg']['ci_high']:+.6f}] "
            f"({time.time() - ts:.1f}s)",
            flush=True,
        )

    best = max(meta_metrics, key=lambda n: meta_metrics[n]["summary"]["ndcg_at_10_mean_positive"])
    pq_best = compute_per_query_metrics(
        pool, resolve("val_targets"), resolve("val_requests"), meta_oof[best]
    )
    save_per_query(pq_best, out_dir / "per_query_best.parquet")
    np.savez_compressed(
        out_dir / "oof_scores.npz",
        **meta_oof,
        equal_zscore=eq_blend,
    )
    results = {
        "experiment_id": exp.get("id", "E-20261217-stack-strong-meta"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "cache": str(resolve("cache")),
            "base_oof": str(resolve("base_oof")),
            "base_models": base_names,
            "context_cols": context_cols,
            "n_folds": n_folds,
            "max_neg": max_neg,
            "n_jobs": n_jobs,
            "seed": seed,
            "meta_models": cfg["meta_models"],
        },
        "pool_rows": int(pool.nrows),
        "n_queries": int(pool.nq),
        "equal_zscore_base_blend": eq_metrics,
        "meta_models": meta_metrics,
        "best_meta": best,
        "best_metrics": meta_metrics[best],
        "elapsed_s": float(time.time() - t0),
    }
    (out_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[h028] best={best}; done {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
