#!/usr/bin/env python3
"""Объединить два extra_ranking npz в один список (primary top-N + secondary top-M).

Нужен для воспроизводимого объединения short24 RRF и archive-msg retrieval
перед `extra_ranking.top_k=100` в H-044/H-045.

Пример:
  python tools/combine_extra_rankings.py \
    --primary artifacts/cluster_upload/short24_rrf_requests_top100.npz \
    --secondary artifacts/cluster_upload/archive_msg_requests_top100.npz \
    --top-primary 50 --top-secondary 50 \
    --out artifacts/cluster_upload/archive50_short50_rrf_requests_top100.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _load(path: str) -> tuple[list[str], np.ndarray]:
    z = np.load(Path(path).expanduser(), allow_pickle=True)
    return [str(x) for x in z["request_ids"]], z["items"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", required=True)
    parser.add_argument("--secondary", required=True)
    parser.add_argument("--top-primary", type=int, default=50)
    parser.add_argument("--top-secondary", type=int, default=50)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    rids_p, arr_p = _load(args.primary)
    rids_s, arr_s = _load(args.secondary)
    map_s = {rid: arr_s[i] for i, rid in enumerate(rids_s)}
    missing = [rid for rid in rids_p if rid not in map_s]
    if missing:
        raise SystemExit(f"Во secondary нет {len(missing)} request_id (пример: {missing[:3]})")
    width = int(args.top_primary) + int(args.top_secondary)
    out = np.full((len(rids_p), width), -1, dtype=np.int32)
    for i, rid in enumerate(rids_p):
        seen: set[int] = set()
        row: list[int] = []
        for arr, limit in ((arr_p[i], args.top_primary), (map_s[rid], args.top_secondary)):
            for x in arr[: int(limit)]:
                it = int(x)
                if it == -1:
                    break
                if it in seen:
                    continue
                seen.add(it)
                row.append(it)
                if len(row) >= width:
                    break
            if len(row) >= width:
                break
        if row:
            out[i, : len(row)] = np.asarray(row, dtype=np.int32)
    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        request_ids=np.asarray(rids_p, dtype=object),
        items=out,
    )
    print(f"[combine] requests={len(rids_p)} width={width} nonempty={int((out[:, 0] != -1).sum())} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
