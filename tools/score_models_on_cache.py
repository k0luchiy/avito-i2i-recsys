#!/usr/bin/env python3
"""Оценить сохранённые финальные модели на произвольном кэше признаков.

Пример:
  PYTHONPATH=src:tools python tools/score_models_on_cache.py \
    --cache artifacts/cluster_upload/h047_full161.parquet \
    --models-dir artifacts/models/h048 \
    --val-requests artifacts/cluster_upload/val_requests.parquet \
    --val-targets artifacts/cluster_upload/val_targets.parquet \
    --out artifacts/runs/score_h048_on_t24/results.json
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

from cluster_eval_lib import (  # noqa: E402
    compare_with_baseline,
    compute_per_query_metrics,
    load_pool,
    save_per_query,
    summarize_metrics,
)


def _resolve(value: str | Path) -> Path:
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else ROOT / p


def _model_predictions(pool, models_dir: Path) -> tuple[np.ndarray, dict[str, np.ndarray], list[str], list[float]]:
    import lightgbm as lgb

    manifest = json.loads((models_dir / "manifest.json").read_text(encoding="utf-8"))
    names = list(manifest["model_names"])
    libs = list(manifest["model_libraries"])
    objs = list(manifest["model_objectives"])
    weights = [float(w) for w in manifest["blend_weights"]]
    if list(manifest["feature_cols"]) != list(pool.feature_cols):
        raise SystemExit("feature_cols manifest.json не совпадают с кэшем")
    X = pool.X
    qidx = pool.qidx
    counts = np.bincount(qidx)
    z_sum = np.zeros(len(qidx), dtype=np.float64)
    preds: dict[str, np.ndarray] = {}
    for name, lib, obj, weight in zip(names, libs, objs, weights):
        if lib == "catboost":
            from catboost import CatBoostClassifier, CatBoostRanker

            if obj == "binary":
                model = CatBoostClassifier()
                model.load_model(str(models_dir / f"{name}.cbm"))
                pred = model.predict_proba(X)[:, 1]
            else:
                model = CatBoostRanker()
                model.load_model(str(models_dir / f"{name}.cbm"))
                pred = model.predict(X)
        else:
            booster = lgb.Booster(model_file=str(models_dir / f"{name}.txt"))
            pred = booster.predict(X)
        sc = np.asarray(pred, dtype=np.float64).reshape(-1)
        preds[name] = sc
        mean = np.bincount(qidx, weights=sc) / np.maximum(counts, 1)
        var = np.bincount(qidx, weights=sc * sc) / np.maximum(counts, 1) - mean * mean
        std = np.sqrt(np.maximum(var, 1e-12))
        z_sum += weight * (sc - mean[qidx]) / std[qidx]
    blend = (z_sum / max(sum(weights), 1e-12)).astype(np.float32)
    return blend, preds, names, weights


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--meta", default=None)
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--val-requests", required=True)
    parser.add_argument("--val-targets", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--baseline", default=None, help="per_query.parquet baseline для парного бутстрепа")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.time()
    pool = load_pool(_resolve(args.cache), meta_path=_resolve(args.meta) if args.meta else None)
    print(f"[score] pool={pool.nrows} queries={pool.nq} features={len(pool.feature_cols)} ({time.time() - t0:.1f}s)", flush=True)
    blend, preds, names, weights = _model_predictions(pool, _resolve(args.models_dir))
    print(f"[score] models scored ({time.time() - t0:.1f}s)", flush=True)
    val_requests = _resolve(args.val_requests)
    val_targets = _resolve(args.val_targets)
    pq_m = compute_per_query_metrics(pool, val_targets, val_requests, blend)
    summary = summarize_metrics(pq_m)
    res: dict[str, object] = {
        "cache": str(_resolve(args.cache)),
        "models_dir": str(_resolve(args.models_dir)),
        "model_names": names,
        "weights": weights,
        "n_rows": pool.nrows,
        "n_queries": pool.nq,
        "summary": summary,
    }
    for name in names:
        pq_i = compute_per_query_metrics(pool, val_targets, val_requests, preds[name])
        res.setdefault("models", {})[name] = summarize_metrics(pq_i)
    out = _resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_per_query(pq_m, out.parent / "per_query.parquet")
    if args.baseline:
        res["comparison_vs_baseline"] = compare_with_baseline(
            pq_m, _resolve(args.baseline),
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[score] NDCG={summary['ndcg_at_10_mean_positive']:.6f} Recall={summary['recall_at_100_mean_positive']:.6f} -> {out}", flush=True)
    if args.baseline:
        c = res["comparison_vs_baseline"]
        print(
            f"[score] vs baseline: dNDCG={c['ndcg']['mean_diff']:+.6f} CI=[{c['ndcg']['ci_low']:+.6f},{c['ndcg']['ci_high']:+.6f}] "
            f"dRecall={c['recall']['mean_diff']:+.6f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
