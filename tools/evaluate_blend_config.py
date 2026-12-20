#!/usr/bin/env python3
"""Локальная оценка блендов OOF-скоров на пуле из cluster-кэша.

Читает `blend_eval` из config.py: путь к полному parquet-кэшу (pyarrow),
OOF-файлы (npz), список блендов (z-score внутри запроса) и baseline
per-query parquet; считает NDCG@10/Recall@100/hit@10, парный бутстреп CI
и сохраняет `results.json` + `per_query_blend.parquet` для primary blend.

Пример:
  PYTHONPATH=src:tools python tools/evaluate_blend_config.py \
      --config configs/E-20261219-liveness-features/config.py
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
    compare_with_baseline,
    compute_per_query_metrics,
    load_pool,
    save_per_query,
    summarize_metrics,
)


def _resolve(value: str | None, default: str | None = None) -> Path | None:
    raw = value if value is not None else default
    if raw is None:
        return None
    p = Path(str(raw)).expanduser()
    return p if p.is_absolute() else ROOT / p


def _zscore(qidx: np.ndarray, scores: np.ndarray) -> np.ndarray:
    sc = np.asarray(scores, dtype=np.float64)
    counts = np.bincount(qidx)
    mean = np.bincount(qidx, weights=sc) / np.maximum(counts, 1)
    var = (
        np.bincount(qidx, weights=sc * sc) / np.maximum(counts, 1)
        - mean * mean
    )
    std = np.sqrt(np.maximum(var, 1e-12))
    return (sc - mean[qidx]) / std[qidx]


def _rank_pct(qidx: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Внутризапросный percentile-rank (1.0 = лучшее значение, меньше = хуже)."""
    sc = np.asarray(scores, dtype=np.float64)
    n = len(qidx)
    order = np.lexsort((np.arange(n), -sc, qidx))
    q_sorted = qidx[order]
    out = np.empty(n, dtype=np.float64)
    starts = np.flatnonzero(np.r_[True, q_sorted[1:] != q_sorted[:-1]])
    ends = np.r_[starts[1:], n]
    for s, e in zip(starts, ends):
        cnt = e - s
        # order[s:e] идёт от лучшего score к худшему: 1.0, ..., 1/cnt.
        out[order[s:e]] = (cnt - np.arange(cnt, dtype=np.float64)) / max(cnt, 1)
    return out


def _softmax_by_query(qidx: np.ndarray, scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    sc = np.asarray(scores, dtype=np.float64)
    nq = int(qidx.max()) + 1 if len(qidx) else 0
    maxes = np.full(nq, -np.inf, dtype=np.float64)
    np.maximum.at(maxes, qidx, sc)
    temp = max(float(temperature), 1e-6)
    exps = np.exp((sc - maxes[qidx]) / temp)
    sums = np.bincount(qidx, weights=exps, minlength=nq)
    return exps / np.maximum(sums[qidx], 1e-12)


def _blend(
    qidx: np.ndarray,
    oof: dict[str, np.ndarray],
    weights: dict[str, float],
    *,
    method: str = "zscore_avg",
) -> np.ndarray:
    total = float(sum(float(w) for w in weights.values()))
    if total <= 0:
        raise ValueError("Сумма весов бленда должна быть > 0")
    if method not in ("zscore_avg", "rank_pct", "softmax_avg"):
        raise ValueError(f"Неизвестный метод бленда: {method!r}")
    z = np.zeros(len(qidx), dtype=np.float64)
    for name, weight in weights.items():
        if float(weight) == 0.0:
            continue
        if name not in oof:
            raise KeyError(f"Нет OOF для модели {name!r}; доступно: {sorted(oof)}")
        if method == "zscore_avg":
            part = _zscore(qidx, oof[name])
        elif method == "rank_pct":
            part = _rank_pct(qidx, oof[name])
        else:
            part = _softmax_by_query(qidx, oof[name])
        z += float(weight) * part
    return (z / total).astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)

    t0 = time.time()
    cfg = load_config(args.config)
    be = cfg["blend_eval"]
    out_dir = _resolve(be.get("output_dir"), f"artifacts/runs/{cfg.get('experiment', {}).get('id')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_path = _resolve(be["pool_cache"])
    meta_path = _resolve(be.get("pool_meta"), str(cache_path) + ".meta.json")
    val_requests = _resolve(be["val_requests"])
    val_targets = _resolve(be["val_targets"])
    baseline_pq = _resolve(be.get("baseline_per_query"))
    bootstrap_samples = int(be.get("bootstrap_samples", 2000))
    bootstrap_seed = int(be.get("bootstrap_seed", 42))

    print(f"[blend] loading pool {cache_path}", flush=True)
    pool = load_pool(cache_path, meta_path=meta_path)
    print(
        f"[blend] pool={pool.nrows} rows, queries={pool.nq}, features={len(pool.feature_cols)} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )

    qidx = pool.qidx
    oof: dict[str, np.ndarray] = {}
    meta_models: dict[str, dict] = {}
    base_oof_path = _resolve(be.get("base_oof"))
    if base_oof_path and base_oof_path.exists():
        z = np.load(base_oof_path)
        for k in z.files:
            if k == "blend" or z[k].shape != (pool.nrows,):
                continue
            oof[k] = z[k].astype(np.float32)
            meta_models[k] = {"source": str(base_oof_path), "kind": "base"}
    for name, path_raw in (be.get("new_oofs") or {}).items():
        path = _resolve(path_raw)
        if path is None or not path.exists():
            raise FileNotFoundError(f"Нет OOF файла для {name}: {path_raw}")
        z = np.load(path)
        key = name if name in z.files else (z.files[0] if z.files else None)
        if key is None or z[key].shape != (pool.nrows,):
            raise ValueError(
                f"OOF {name} из {path} не совпадает с pool.nrows={pool.nrows}: "
                f"{[(k, z[k].shape) for k in z.files]}"
            )
        oof[name] = z[key].astype(np.float32)
        meta_models[name] = {"source": str(path), "key": key, "kind": "new"}

    results_models: dict[str, dict] = {}
    # индивидуальные метрики всех загруженных моделей
    for name, scores in oof.items():
        pq = compute_per_query_metrics(pool, val_targets, val_requests, scores)
        results_models[name] = {
            "summary": summarize_metrics(pq),
            **meta_models.get(name, {}),
        }
        print(
            f"[blend] model {name}: NDCG={results_models[name]['summary']['ndcg_at_10_mean_positive']:.6f}, "
            f"Recall={results_models[name]['summary']['recall_at_100_mean_positive']:.6f}",
            flush=True,
        )

    blends = list(be.get("blends") or [])
    if not blends:
        raise SystemExit("blend_eval.blends пуст")
    results_blends: dict[str, dict] = {}
    per_query_store: dict[str, dict] = {}
    primary_name = str(be.get("primary_blend") or blends[0]["name"])
    for spec in blends:
        name = str(spec["name"])
        weights = {str(k): float(v) for k, v in spec["weights"].items()}
        method = str(spec.get("method", "zscore_avg"))
        scores = _blend(qidx, oof, weights, method=method)
        pq = compute_per_query_metrics(pool, val_targets, val_requests, scores)
        summary = summarize_metrics(pq)
        item = {
            "weights": weights,
            "method": method,
            "summary": summary,
            "elapsed_s": float(time.time() - t0),
        }
        if baseline_pq is not None and baseline_pq.exists():
            comp = compare_with_baseline(
                pq,
                baseline_pq,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed,
            )
            item["comparison_vs_baseline"] = comp
        results_blends[name] = item
        per_query_store[name] = pq
        comp_txt = ""
        if "comparison_vs_baseline" in item:
            nd = item["comparison_vs_baseline"]["ndcg"]
            rc = item["comparison_vs_baseline"]["recall"]
            comp_txt = (
                f" | ΔNDCG={nd['mean_diff']:+.6f} CI=[{nd['ci_low']:+.6f},{nd['ci_high']:+.6f}]"
                f" | ΔRecall={rc['mean_diff']:+.6f} CI=[{rc['ci_low']:+.6f},{rc['ci_high']:+.6f}]"
            )
        print(
            f"[blend] {name}: NDCG={summary['ndcg_at_10_mean_positive']:.6f}, "
            f"Recall={summary['recall_at_100_mean_positive']:.6f}{comp_txt}",
            flush=True,
        )

    if primary_name not in per_query_store:
        raise SystemExit(f"primary_blend={primary_name!r} отсутствует в blends")
    save_per_query(per_query_store[primary_name], out_dir / "per_query_blend.parquet")
    save_per_query(per_query_store[primary_name], out_dir / "per_query.parquet")
    results = {
        "experiment_id": cfg.get("experiment", {}).get("id"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "pool_cache": str(cache_path),
            "baseline_per_query": str(baseline_pq) if baseline_pq else None,
            "primary_blend": primary_name,
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_seed": bootstrap_seed,
        },
        "pool_rows": int(pool.nrows),
        "n_queries": int(pool.nq),
        "models": results_models,
        "blends": results_blends,
        "elapsed_s": float(time.time() - t0),
    }
    (out_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[blend] saved {out_dir}/results.json ({time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
