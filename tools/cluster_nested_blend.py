#!/usr/bin/env python3
"""H-031: nested-подбор весов z-score бленда 4 моделей H-019 по фолдам (кластер)."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from avito_i2i.core.config import load_config  # noqa: E402
from cluster_eval_lib import (  # noqa: E402
    Pool,
    compare_per_query,
    compare_with_baseline,
    compute_per_query_metrics,
    compute_user_folds,
    paired_bootstrap_ci,
    summarize_metrics,
)


def _load_minimal_pool(cache_path: Path) -> Pool:
    t = pq.read_table(cache_path, columns=["qidx", "user_id", "item_id", "rel"])
    n = t.num_rows
    return Pool(
        qidx=t["qidx"].to_numpy(zero_copy_only=False),
        user_id=t["user_id"].to_numpy(zero_copy_only=False),
        item_id=t["item_id"].to_numpy(zero_copy_only=False),
        rel=t["rel"].to_numpy(zero_copy_only=False),
        X=np.empty((n, 0), dtype=np.float32),
        feature_cols=[],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)

    t0 = time.time()
    cfg = load_config(args.config)
    paths_cfg = cfg["paths"]
    run_cfg = cfg["run"]
    base_names = list(cfg["base_models"])

    def resolve(key: str) -> Path:
        p = Path(paths_cfg[key])
        return p if p.is_absolute() else ROOT / p

    n_folds = int(run_cfg.get("n_folds", 5))
    seed = int(run_cfg.get("seed", 42))
    bootstrap_samples = int(run_cfg.get("bootstrap_samples", 2000))
    bootstrap_seed = int(run_cfg.get("bootstrap_seed", 42))
    out_dir = resolve("output_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[h031] loading pool {resolve('cache')}", flush=True)
    pool = _load_minimal_pool(resolve("cache"))
    val_targets = resolve("val_targets")
    val_requests = resolve("val_requests")
    baseline = resolve("baseline_per_query")
    fold_arr_row = compute_user_folds(
        pool.user_id, val_requests, n_folds=n_folds, seed=seed
    )
    query_fold = fold_arr_row[pool.order_q[pool.starts]]
    print(
        f"[h031] pool={pool.nrows} nq={pool.nq} folds={n_folds} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    z = np.load(resolve("base_oof"))
    qidx = pool.qidx
    counts = np.bincount(qidx)
    zscores = []
    for name in base_names:
        sc = np.asarray(z[name], dtype=np.float64)
        mean = np.bincount(qidx, weights=sc) / np.maximum(counts, 1)
        var = (
            np.bincount(qidx, weights=sc * sc) / np.maximum(counts, 1)
            - mean * mean
        )
        std = np.sqrt(np.maximum(var, 1e-12))
        zscores.append(((sc - mean[qidx]) / std[qidx]).astype(np.float32))
    Z = np.stack(zscores, axis=1)  # (nrows, 4)
    print(f"[h031] zscores ready ({time.time() - t0:.1f}s)", flush=True)

    grid_cfg = cfg["weight_grid"]
    grids = [list(grid_cfg[n]) for n in base_names]
    combos = []
    for combo in itertools.product(*grids):
        if sum(combo) <= 0:
            continue
        combos.append(tuple(float(x) for x in combo))
    # дедупликация пропорциональных весов
    unique: list[tuple[float, ...]] = []
    seen: set[tuple[float, ...]] = set()
    for combo in combos:
        s = sum(combo)
        norm = tuple(round(x / s, 6) for x in combo)
        if norm not in seen:
            seen.add(norm)
            unique.append(combo)
    combos = unique
    print(f"[h031] combos={len(combos)}", flush=True)

    # метрики всех комбинаций (NDCG/Recall/hit10 per query)
    combo_ndcg = np.empty((len(combos), pool.nq), dtype=np.float32)
    combo_recall = np.empty((len(combos), pool.nq), dtype=np.float32)
    combo_hit10 = np.empty((len(combos), pool.nq), dtype=np.float32)
    eq_idx = None
    eq_weights = tuple(1.0 for _ in base_names)
    for ci, w in enumerate(combos):
        if all(abs(a - b) < 1e-12 for a, b in zip(w, eq_weights)):
            eq_idx = ci
        score = (Z @ np.asarray(w, dtype=np.float32)) / float(sum(w))
        pq_m = compute_per_query_metrics(pool, val_targets, val_requests, score)
        combo_ndcg[ci] = np.asarray(pq_m["ndcg"], dtype=np.float32)
        combo_recall[ci] = np.asarray(pq_m["recall"], dtype=np.float32)
        combo_hit10[ci] = np.asarray(pq_m["hit10"], dtype=np.float32)
        if ci == 0:
            ref_metrics = pq_m
        if (ci + 1) % 10 == 0:
            print(f"[h031] computed {ci + 1}/{len(combos)} ({time.time() - t0:.1f}s)", flush=True)
    if eq_idx is None:
        eq_pq = compute_per_query_metrics(
            pool,
            val_targets,
            val_requests,
            Z.mean(axis=1),
        )
        eq_ndcg = np.asarray(eq_pq["ndcg"], dtype=np.float32)
    else:
        eq_ndcg = combo_ndcg[eq_idx]
    print(
        f"[h031] all combos computed ({time.time() - t0:.1f}s), eq_ndcg={float(eq_ndcg.mean()):.6f}",
        flush=True,
    )

    nested_ndcg = np.empty(pool.nq, dtype=np.float32)
    nested_recall = np.empty(pool.nq, dtype=np.float32)
    nested_hit10 = np.empty(pool.nq, dtype=np.float32)
    fold_info = []
    for fold in range(n_folds):
        train_mask = query_fold != fold
        val_mask = query_fold == fold
        means = combo_ndcg[:, train_mask].mean(axis=1)
        best_ci = int(np.argmax(means))
        nested_ndcg[val_mask] = combo_ndcg[best_ci, val_mask]
        nested_recall[val_mask] = combo_recall[best_ci, val_mask]
        nested_hit10[val_mask] = combo_hit10[best_ci, val_mask]
        fold_info.append(
            {
                "fold": fold,
                "n_train": int(train_mask.sum()),
                "n_val": int(val_mask.sum()),
                "chosen_weights": dict(zip(base_names, combos[best_ci])),
                "train_ndcg": float(means[best_ci]),
                "val_ndcg": float(combo_ndcg[best_ci, val_mask].mean()),
                "val_recall": float(combo_recall[best_ci, val_mask].mean()),
                "val_hit10": float(combo_hit10[best_ci, val_mask].mean()),
                "val_eq_ndcg": float(eq_ndcg[val_mask].mean()),
                "val_delta_vs_eq": float(
                    combo_ndcg[best_ci, val_mask].mean() - eq_ndcg[val_mask].mean()
                ),
            }
        )
        print(f"[h031] {fold_info[-1]}", flush=True)

    overall_means = combo_ndcg.mean(axis=1)
    best_overall_ci = int(np.argmax(overall_means))
    nested_summary = {
        "ndcg_at_10_mean_positive": float(nested_ndcg.mean()),
        "recall_at_100_mean_positive": float(nested_recall.mean()),
        "hit_at_10_positive": float(nested_hit10.mean()),
        "n_queries": int(pool.nq),
    }
    nested_vs_eq = paired_bootstrap_ci(
        nested_ndcg, eq_ndcg, n_samples=bootstrap_samples, seed=bootstrap_seed
    )
    # сравнение nested с baseline H-019 (по request_id)
    nested_dict = {
        "request_id": list(ref_metrics["request_id"]),
        "user_id": list(ref_metrics["user_id"]),
        "ndcg": nested_ndcg.astype(np.float64),
        "recall": nested_recall.astype(np.float64),
        "hit10": nested_hit10.astype(np.float64),
    }
    nested_vs_baseline = compare_with_baseline(
        nested_dict,
        baseline,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
    )
    # лучшие веса на всей валидации (описательно, с in-sample оговоркой)
    best_weights = dict(zip(base_names, combos[best_overall_ci]))
    best_overall_ndcg = float(combo_ndcg[best_overall_ci].mean())
    best_overall_vs_eq = paired_bootstrap_ci(
        combo_ndcg[best_overall_ci],
        eq_ndcg,
        n_samples=bootstrap_samples,
        seed=bootstrap_seed,
    )

    table = pa.table(
        {
            "request_id": pa.array(ref_metrics["request_id"], type=pa.string()),
            "user_id": pa.array(ref_metrics["user_id"], type=pa.int64()),
            "ndcg_nested": pa.array(nested_ndcg.astype(np.float64), type=pa.float64()),
            "ndcg_equal": pa.array(eq_ndcg.astype(np.float64), type=pa.float64()),
            "recall_nested": pa.array(nested_recall.astype(np.float64), type=pa.float64()),
            "hit10_nested": pa.array(nested_hit10.astype(np.float64), type=pa.float64()),
        }
    )
    pq.write_table(table, str(out_dir / "per_query_nested.parquet"), compression="zstd")
    results = {
        "experiment_id": cfg.get("experiment", {}).get("id", "E-20261217-blend-nested"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "base_models": base_names,
            "weight_grid": grid_cfg,
            "n_combos": len(combos),
            "n_folds": n_folds,
            "seed": seed,
        },
        "equal_blend_ndcg": float(eq_ndcg.mean()),
        "nested": {
            "summary": nested_summary,
            "comparison_vs_equal_blend": nested_vs_eq,
            "comparison_vs_baseline": nested_vs_baseline,
            "folds": fold_info,
        },
        "best_overall_weights": best_weights,
        "best_overall_ndcg": best_overall_ndcg,
        "best_overall_vs_equal": best_overall_vs_eq,
        "elapsed_s": float(time.time() - t0),
    }
    (out_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[h031] nested_ndcg={nested_summary['ndcg_at_10_mean_positive']:.6f} "
        f"delta_vs_eq={nested_vs_eq['mean_diff']:+.6f} "
        f"CI=[{nested_vs_eq['ci_low']:+.6f},{nested_vs_eq['ci_high']:+.6f}] "
        f"best_all={best_weights} {best_overall_ndcg:.6f}; done {time.time() - t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
