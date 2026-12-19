#!/usr/bin/env python3
"""Добавить query-relative признаки к pool_v3.parquet (numpy + pyarrow, без polars).

Для выбранных числовых признаков считаются within-query:
- percentile rank (`best = 1/n`, как в derived_features v3);
- difference from query mean.

Пример:
  python tools/add_qrel_features.py \
    --pool artifacts/cluster_cache/pool_v3.parquet \
    --out artifacts/cluster_cache/pool_v3_qrel.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FEATURES = [
    "item_views_24h",
    "item_views_all",
    "item_age_last_h",
    "item_msg_rate",
    "item_fav_rate",
    "views_per_hour",
    "anchor_views_24h",
    "exp_support",
    "hist_age_h",
    "hist_n_events",
]


def add_qrel(table: pa.Table, features: list[str]) -> tuple[pa.Table, list[str]]:
    qidx = table["qidx"].to_numpy(zero_copy_only=False).astype(np.int64)
    n = len(qidx)
    if n == 0:
        return table, []
    nq = int(qidx.max()) + 1
    order_q = np.argsort(qidx, kind="stable")
    qs = qidx[order_q]
    starts = np.searchsorted(qs, np.arange(nq))
    ends = np.searchsorted(qs, np.arange(nq), side="right")
    sizes = ends - starts
    new_cols: dict[str, pa.Array] = {}
    new_names: list[str] = []
    for col in features:
        if col not in table.column_names:
            raise ValueError(f"Нет колонки {col}")
        vals = table[col].to_numpy(zero_copy_only=False).astype(np.float32)
        vals_s = vals[order_q]
        # Безопасные суммы/средние даже для запросов с 0 кандидатов.
        counts = np.bincount(qidx, minlength=nq)
        sums = np.bincount(qidx, weights=vals, minlength=nq)
        means = sums / np.maximum(counts, 1)
        means_row = means[qidx]
        diff = vals - means_row
        rank = np.zeros(n, dtype=np.float32)
        for qi in range(nq):
            s, e = int(starts[qi]), int(ends[qi])
            k = e - s
            if k <= 0:
                continue
            idx = order_q[s:e]
            v = vals[idx]
            # Средний ранг (average rank) для ties, как в derived_features v3:
            # лучший имеет ранг 1/k, худший k/k, одинаковые значения — один ранг.
            order_desc = np.argsort(-v, kind="stable")
            v_sorted = v[order_desc]
            ranks_sorted = np.empty(k, dtype=np.float32)
            i = 0
            while i < k:
                j = i + 1
                while j < k and v_sorted[j] == v_sorted[i]:
                    j += 1
                avg_rank = 0.5 * ((i + 1) + j)
                ranks_sorted[i:j] = avg_rank / float(k)
                i = j
            r = np.empty(k, dtype=np.float32)
            r[order_desc] = ranks_sorted
            rank[idx] = r
        name_rank = f"qrel_{col}_rank"
        name_diff = f"qrel_{col}_diff"
        new_cols[name_rank] = pa.array(rank)
        new_cols[name_diff] = pa.array(diff)
        new_names.extend([name_rank, name_diff])
    out = table
    for name, arr in new_cols.items():
        out = out.append_column(name, arr)
    return out, new_names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", default="artifacts/cluster_cache/pool_v3.parquet")
    parser.add_argument("--meta", default=None)
    parser.add_argument("--out", default="artifacts/cluster_cache/pool_v3_qrel.parquet")
    args = parser.parse_args(argv)
    pool_path = Path(args.pool)
    meta_path = Path(args.meta) if args.meta else Path(str(pool_path) + ".meta.json")
    out_path = Path(args.out)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    old_features = list(meta["feature_cols"])
    table = pq.read_table(pool_path)
    table, new_names = add_qrel(table, FEATURES)
    all_cols = old_features + new_names
    keep_cols = ["qidx", "user_id", "item_id", "rel"] + all_cols
    table = table.select(keep_cols)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(out_path), compression="zstd")
    new_meta = {
        "feature_cols": all_cols,
        "qidx_maps_to": meta.get("qidx_maps_to", "val_requests_parquet_row_index"),
    }
    Path(str(out_path) + ".meta.json").write_text(
        json.dumps(new_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[qrel] rows={table.num_rows} old_features={len(old_features)} "
        f"new_features={len(new_names)} total={len(all_cols)} out={out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
