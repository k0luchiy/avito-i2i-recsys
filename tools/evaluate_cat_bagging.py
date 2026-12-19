#!/usr/bin/env python3
"""H-033: оценка бленда H-031 с seed-bagging CatBoost YetiRank (кластер)."""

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
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from avito_i2i.core.config import load_config  # noqa: E402
from cluster_eval_lib import (  # noqa: E402
    Pool,
    compare_per_query,
    compare_with_baseline,
    compute_per_query_metrics,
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


def _z(qidx: np.ndarray, scores: np.ndarray) -> np.ndarray:
    counts = np.bincount(qidx)
    sc = np.asarray(scores, dtype=np.float64)
    mean = np.bincount(qidx, weights=sc) / np.maximum(counts, 1)
    var = (
        np.bincount(qidx, weights=sc * sc) / np.maximum(counts, 1)
        - mean * mean
    )
    std = np.sqrt(np.maximum(var, 1e-12))
    return ((sc - mean[qidx]) / std[qidx]).astype(np.float64)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)

    t0 = time.time()
    cfg = load_config(args.config)
    paths_cfg = cfg["paths"]
    run_cfg = cfg["run"]

    def resolve(key: str) -> Path:
        p = Path(paths_cfg[key])
        return p if p.is_absolute() else ROOT / p

    pool = _load_minimal_pool(resolve("cache"))
    qidx = pool.qidx
    val_targets = resolve("val_targets")
    val_requests = resolve("val_requests")
    baseline_h031 = resolve("baseline_per_query")
    baseline_h019 = resolve("baseline_h019")
    out_dir = resolve("output_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    boot_n = int(run_cfg.get("bootstrap_samples", 2000))
    boot_seed = int(run_cfg.get("bootstrap_seed", 42))

    base = np.load(resolve("base_oof"))
    new = np.load(resolve("bagging_oof"))
    z_lgb_lr = _z(qidx, base["lgb_lambdarank"])
    z_lgb_bin = _z(qidx, base["lgb_binary"])
    z_cat44 = _z(qidx, base["cat_yetirank"])
    z_cat46 = _z(qidx, new["cat_yetirank_s46"])
    z_cat47 = _z(qidx, new["cat_yetirank_s47"])
    z_cat_bag = (z_cat44 + z_cat46 + z_cat47) / 3.0

    blend_h031 = (0.5 * z_lgb_lr + 0.25 * z_lgb_bin + 1.0 * z_cat44) / 1.75
    blend_bag = (0.5 * z_lgb_lr + 0.25 * z_lgb_bin + 1.0 * z_cat_bag) / 1.75
    pq_h031 = compute_per_query_metrics(pool, val_targets, val_requests, blend_h031)
    pq_bag = compute_per_query_metrics(pool, val_targets, val_requests, blend_bag)

    seed_metrics = {}
    for label, zarr in [("cat_yetirank_s46", z_cat46), ("cat_yetirank_s47", z_cat47), ("cat_mean_s44_46_47", z_cat_bag)]:
        pqi = compute_per_query_metrics(pool, val_targets, val_requests, zarr)
        seed_metrics[label] = summarize_metrics(pqi)["ndcg_at_10_mean_positive"]

    summary_h031 = summarize_metrics(pq_h031)
    summary_bag = summarize_metrics(pq_bag)
    comp_bag_h031 = compare_per_query(
        pq_bag, pq_h031, bootstrap_samples=boot_n, bootstrap_seed=boot_seed
    )
    comp_bag_h019 = compare_with_baseline(
        pq_bag, baseline_h019, bootstrap_samples=boot_n, bootstrap_seed=boot_seed
    )
    comp_h031_h031 = compare_with_baseline(
        pq_h031, baseline_h031, bootstrap_samples=boot_n, bootstrap_seed=boot_seed
    )

    table = pa.table(
        {
            "request_id": pa.array(pq_bag["request_id"], type=pa.string()),
            "user_id": pa.array(pq_bag["user_id"], type=pa.int64()),
            "ndcg": pa.array(np.asarray(pq_bag["ndcg"], dtype=np.float64), type=pa.float64()),
            "recall": pa.array(np.asarray(pq_bag["recall"], dtype=np.float64), type=pa.float64()),
            "hit10": pa.array(np.asarray(pq_bag["hit10"], dtype=np.float64), type=pa.float64()),
        }
    )
    pq.write_table(table, str(out_dir / "per_query_bag.parquet"), compression="zstd")
    results = {
        "experiment_id": cfg.get("experiment", {}).get("id", "E-20261217-cat-bagging"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "reproduced_h031": {
            "summary": summary_h031,
            "delta_to_h031_file": comp_h031_h031["ndcg"],
        },
        "new_cat_seed_models": seed_metrics,
        "bagging": {
            "summary": summary_bag,
            "comparison_vs_h031": comp_bag_h031,
            "comparison_vs_h019": comp_bag_h019,
        },
        "elapsed_s": float(time.time() - t0),
    }
    (out_dir / "bagging_eval.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[h033] h031_repro={summary_h031['ndcg_at_10_mean_positive']:.6f} "
        f"bagging={summary_bag['ndcg_at_10_mean_positive']:.6f} "
        f"delta_vs_h031={comp_bag_h031['ndcg']['mean_diff']:+.6f} "
        f"CI=[{comp_bag_h031['ndcg']['ci_low']:+.6f},{comp_bag_h031['ndcg']['ci_high']:+.6f}] "
        f"delta_vs_h019={comp_bag_h019['ndcg']['mean_diff']:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
