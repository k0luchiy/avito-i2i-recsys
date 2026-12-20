#!/usr/bin/env python3
"""Диагностика потери сигнала при склейке short24 RRF и archive_msg в один npz.

Считает standalone NDCG@10 / Recall@100 источников, покрытие union-пула и долю
пар «запрос–цель», которые в старой склейке (`short top-50 + archive top-100` с
одним префиксом `shortsrc`) получают ранг 51+ (теряя собственный rank/score).

Запуск:
  uv run python tools/diagnose_extra_sources.py \
      --short-npz artifacts/cluster_upload/short24_rrf_exp1_i2i05_top100.npz \
      --archive-npz artifacts/cluster_upload/archive_msg_val_top150.npz \
      --out artifacts/diagnostics/extra_sources.json \
      --md analysis/extra_sources.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from avito_i2i.validation.metrics import evaluate_queries

ROOT = Path(__file__).resolve().parents[1]


def _resolve(value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else ROOT / p


def _load_npz(path: Path, top_k: int) -> tuple[list[str], list[list[int]], dict[str, np.ndarray]]:
    z = np.load(path, allow_pickle=True)
    rids = [str(x) for x in z["request_ids"]]
    items = z["items"]
    n, w = items.shape
    k = min(top_k, w)
    rankings: list[list[int]] = []
    for i in range(n):
        row = []
        seen = set()
        for j in range(k):
            it = int(items[i, j])
            if it == -1:
                break
            if it in seen:
                continue
            seen.add(it)
            row.append(it)
            if len(row) >= top_k:
                break
        rankings.append(row)
    arrays = {}
    for key in z.files:
        if key in ("request_ids", "items"):
            continue
        arr = np.asarray(z[key])
        if arr.ndim == 2 and arr.shape[0] == n:
            arrays[key] = arr
    return rids, rankings, arrays


def _metrics(rankings: dict[str, list[int]], relevant: dict[str, set[int]], n_queries: int) -> dict[str, float]:
    m = evaluate_queries(rankings, relevant, k_ndcg=10, k_recall=100, total_queries=n_queries)
    return {
        "ndcg_at_10_mean_positive": float(m["ndcg_at_k_mean_positive"]),
        "recall_at_100_mean_positive": float(m["recall_at_k_mean_positive"]),
        "hit_at_10_positive": float(
            sum(
                1
                for rid, rel in relevant.items()
                if any(it in rel for it in rankings.get(rid, [])[:10])
            )
            / max(len(relevant), 1)
        ),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-requests", default="artifacts/cluster_upload/val_requests.parquet")
    p.add_argument("--val-targets", default="artifacts/cluster_upload/val_targets.parquet")
    p.add_argument("--short-npz", default="artifacts/cluster_upload/short24_rrf_exp1_i2i05_top100.npz")
    p.add_argument("--archive-npz", default="artifacts/cluster_upload/archive_msg_val_top150.npz")
    p.add_argument("--short-top-k", type=int, default=50)
    p.add_argument("--archive-top-k", type=int, default=100)
    p.add_argument("--out", default="artifacts/diagnostics/extra_sources.json")
    p.add_argument("--md", default="analysis/extra_sources.md")
    args = p.parse_args(argv)

    req = pl.read_parquet(_resolve(args.val_requests), columns=["request_id"])
    request_ids = [str(x) for x in req["request_id"].to_list()]
    tg = pl.read_parquet(_resolve(args.val_targets), columns=["request_id", "target_item_id"])
    grouped = tg.group_by("request_id").agg(pl.col("target_item_id").implode().alias("items"))
    relevant = {str(r["request_id"]): set(int(x) for x in r["items"]) for r in grouped.iter_rows(named=True)}

    short_ids, short_lists, short_arrays = _load_npz(_resolve(args.short_npz), args.short_top_k)
    arch_ids, arch_lists, arch_arrays = _load_npz(_resolve(args.archive_npz), args.archive_top_k)
    short_map = {rid: lst for rid, lst in zip(short_ids, short_lists)}
    arch_map = {rid: lst for rid, lst in zip(arch_ids, arch_lists)}
    short_rankings = {rid: short_map.get(rid, []) for rid in request_ids}
    arch_rankings = {rid: arch_map.get(rid, []) for rid in request_ids}

    # Старая склейка: short top-N, затем archive top-M, дедуп; одно поле ranks.
    old_lists: dict[str, list[int]] = {}
    old_rank: dict[tuple[str, int], int] = {}
    new_arch_rank: dict[tuple[str, int], int] = {}
    new_short_rank: dict[tuple[str, int], int] = {}
    for rid in request_ids:
        seen: set[int] = set()
        merged: list[int] = []
        for it in short_map.get(rid, []):
            if it in seen:
                continue
            seen.add(it)
            merged.append(it)
        for it in arch_map.get(rid, []):
            if it in seen:
                continue
            seen.add(it)
            merged.append(it)
        old_lists[rid] = merged
        for r, it in enumerate(merged, start=1):
            old_rank[(rid, it)] = r
        for r, it in enumerate(short_map.get(rid, []), start=1):
            new_short_rank[(rid, it)] = r
        for r, it in enumerate(arch_map.get(rid, []), start=1):
            new_arch_rank[(rid, it)] = r

    n_queries = len(request_ids)
    short_m = _metrics(short_rankings, relevant, n_queries)
    arch_m = _metrics(arch_rankings, relevant, n_queries)
    old_m = _metrics(old_lists, relevant, n_queries)

    # Анализ пар запрос-цель: в union-пуле, archive-only, ranks.
    total_target_pairs = sum(len(v) for v in relevant.values())
    union_covered_pairs = 0
    archive_only_pairs = 0
    archive_only_rank_old_gt50 = 0
    archive_only_old_rank_sum = 0
    archive_only_new_rank_le10 = 0
    archive_only_new_rank_le100 = 0
    old_rank_gt50_all = 0
    union_covered_positive_queries = 0
    for rid, rel in relevant.items():
        merged_set = set(old_lists.get(rid, []))
        if rel & merged_set:
            union_covered_positive_queries += 1
        for it in rel:
            if it not in merged_set:
                continue
            union_covered_pairs += 1
            in_old = (rid, it) in old_rank
            if in_old and old_rank[(rid, it)] > 50:
                old_rank_gt50_all += 1
            if (rid, it) in new_arch_rank and (rid, it) not in new_short_rank:
                archive_only_pairs += 1
                ar = new_arch_rank[(rid, it)]
                orank = old_rank.get((rid, it))
                if orank is not None and orank > 50:
                    archive_only_rank_old_gt50 += 1
                    archive_only_old_rank_sum += orank
                if ar <= 10:
                    archive_only_new_rank_le10 += 1
                if ar <= 100:
                    archive_only_new_rank_le100 += 1

    summary = {
        "requests": n_queries,
        "positive_requests": len(relevant),
        "target_pairs_total": total_target_pairs,
        "short_top_k": args.short_top_k,
        "archive_top_k": args.archive_top_k,
        "available_optional_arrays": {
            "short": sorted(short_arrays),
            "archive": sorted(arch_arrays),
        },
        "metrics": {
            "short_standalone": short_m,
            "archive_standalone": arch_m,
            "old_concatenated_order": old_m,
        },
        "union_pool_metrics": {
            "covered_target_pairs": union_covered_pairs,
            "covered_target_pair_share": round(union_covered_pairs / max(total_target_pairs, 1), 6),
            "covered_positive_queries": union_covered_positive_queries,
            "covered_positive_query_share": round(union_covered_positive_queries / max(len(relevant), 1), 6),
        },
        "archive_only_target_pairs": {
            "pairs": archive_only_pairs,
            "share_of_all_target_pairs": round(archive_only_pairs / max(total_target_pairs, 1), 6),
            "pairs_old_rank_gt50": archive_only_rank_old_gt50,
            "share_old_rank_gt50": round(
                archive_only_rank_old_gt50 / max(archive_only_pairs, 1), 6
            ),
            "mean_old_rank": round(
                archive_only_old_rank_sum / max(archive_only_rank_old_gt50, 1), 2
            ),
            "pairs_new_archive_rank_le10": archive_only_new_rank_le10,
            "pairs_new_archive_rank_le100": archive_only_new_rank_le100,
        },
        "all_covered_target_pairs_old_rank_gt50": old_rank_gt50_all,
    }
    out_path = _resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    if args.md:
        md = [
            "# Диагностика разделения extra_ranking источников",
            "",
            "_Сгенерировано `tools/diagnose_extra_sources.py`._",
            "",
            "| Вариант | NDCG@10 | Recall@100 |",
            "|---|---:|---:|",
            f"| short24 standalone (top-{args.short_top_k}) | {short_m['ndcg_at_10_mean_positive']:.6f} | {short_m['recall_at_100_mean_positive']:.6f} |",
            f"| archive_msg standalone (top-{args.archive_top_k}) | {arch_m['ndcg_at_10_mean_positive']:.6f} | {arch_m['recall_at_100_mean_positive']:.6f} |",
            f"| старая склейка (short→archive, top-10 = short top-10) | {old_m['ndcg_at_10_mean_positive']:.6f} | {old_m['recall_at_100_mean_positive']:.6f} |",
            "",
            f"- Пар «запрос–цель» в union-пуле: {union_covered_pairs} / {total_target_pairs} "
            f"({union_covered_pairs / max(total_target_pairs, 1):.2%})",
            f"- Archive-only пар (нет в short top-{args.short_top_k}, но есть в archive top-{args.archive_top_k}): "
            f"{archive_only_pairs}; из них со старым рангом >50: {archive_only_rank_old_gt50} "
            f"({archive_only_rank_old_gt50 / max(archive_only_pairs, 1):.2%}), "
            f"средний старый ранг {summary['archive_only_target_pairs']['mean_old_rank']:.1f}; "
            f"в новом отдельном признаке archive_rank <=10: {archive_only_new_rank_le10}.",
            f"- Опциональные массивы: short={sorted(short_arrays)}, archive={sorted(arch_arrays)}.",
            "",
            "Вывод: старая склейка действительно присваивает archive-only целям ранг 51+ и",
            "не передаёт ранкеру их собственный ранг/скор; разделение на независимые источники",
            "устраняет эту потерю информации.",
        ]
        md_path = _resolve(args.md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
