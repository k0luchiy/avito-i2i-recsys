#!/usr/bin/env python3
"""Оценка baseline по популярности в группе (microcat_id, region_id) на исторической отсечке.

Пример:
    uv run python tools/evaluate_baseline.py configs/E-20261216-baseline-popularity/config.py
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

import polars as pl  # noqa: E402

from avito_i2i.core.config import load_config  # noqa: E402
from avito_i2i.core.paths import data_file, run_dir  # noqa: E402
from avito_i2i.data.loaders import load_catalog, load_first_message_pairs  # noqa: E402
from avito_i2i.ranking import (  # noqa: E402
    group_top_to_lists,
    messaged_to_dict,
    select_top_by_group_popularity,
)
from avito_i2i.snapshots import build_group_top_items, build_item_event_counts  # noqa: E402
from avito_i2i.tracking.frontmatter import replace_results_block, update_frontmatter  # noqa: E402
from avito_i2i.validation import build_historical_split, evaluate_queries  # noqa: E402
from avito_i2i.validation.metrics import per_query_scores  # noqa: E402
from avito_i2i.validation.splits import US_PER_HOUR  # noqa: E402
from hypotheses import update_hypotheses_file  # noqa: E402


def _fmt(x: float | int) -> str:
    if isinstance(x, float):
        if x != x:  # nan
            return "nan"
        return f"{x:.6f}" if abs(x) < 1 else f"{x:.4f}"
    return str(x)


def _results_block(results: dict) -> str:
    split = results["split"]
    metrics = results["metrics"]
    cfg = results["baseline"]
    lines = [
        f"_Обновлено автоматически: {results['updated_at']}; артефакты: `artifacts/runs/{results['experiment_id']}`_",
        "",
        f"Baseline: популярность (`{cfg['score_event_type']}`) в группе `(microcat_id, region_id)`, "
        f"snapshot cutoff `{results['snapshot_cutoff_hours']:+.1f}ч`, "
        f"top-{cfg['top_n_per_group']} на группу, кандидатов до {cfg['top_k_candidates']}.",
        "",
        "| Метрика | Значение |",
        "|---|---:|",
        f"| запросов в окне валидации | {split['n_requests']} |",
        f"| запросов с непустым R_q | {split['n_positive_requests']} ({split['positive_fraction']:.4f}) |",
        f"| пар запрос–цель | {split['n_targets']} |",
        f"| целей на позитивный запрос (среднее) | {split['avg_targets_per_positive']:.3f} |",
        f"| **NDCG@10 (mean_positive)** | **{metrics['ndcg_at_10_mean_positive']:.6f}** |",
        f"| NDCG@10 (mean_all) | {metrics['ndcg_at_10_mean_all']:.6f} |",
        f"| **Recall@100 кандидатогенерации (mean_positive)** | **{metrics['recall_at_100_mean_positive']:.6f}** |",
        f"| Recall@100 (mean_all) | {metrics['recall_at_100_mean_all']:.6f} |",
        f"| hit@10 (доля позитивных запросов с попаданием в top-10) | {metrics['hit_at_10_positive']:.4f} |",
        f"| покрытие top-100 (доля позитивных запросов с попаданием в top-100) | {metrics['coverage_at_100_positive']:.4f} |",
        f"| среднее число кандидатов на позитивный запрос | {metrics['avg_candidates_positive']:.1f} |",
        f"| нарушений ограничений | {results['constraints']['violations']} |",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="путь к config.py эксперимента")
    parser.add_argument("--set", action="append", default=None, help="override конфига: key=value")
    parser.add_argument("--no-update", action="store_true", help="не обновлять README/HYPOTHESES")
    args = parser.parse_args(argv)

    t_start = time.time()
    cfg = load_config(args.config, overrides=args.set)
    exp = cfg.get("experiment", {})
    exp_id = exp.get("id") or Path(args.config).parent.name
    val_cfg = cfg.get("validation", {})
    data_cfg = cfg.get("data", {})
    base_cfg = cfg.get("baseline")
    if not isinstance(base_cfg, dict):
        raise SystemExit("В конфиге нет секции baseline")
    if base_cfg.get("kind") != "group_popularity":
        raise SystemExit(f"Неизвестный baseline.kind: {base_cfg.get('kind')!r}")

    catalog_path = data_file(data_cfg["catalog_filename"])
    history_path = data_file(data_cfg["history_filename"])
    catalog = load_catalog(catalog_path)

    cutoff_hours = float(base_cfg["cutoff_hours"])
    cutoff_us = int(cutoff_hours * US_PER_HOUR)
    request_window_hours = float(val_cfg.get("request_window_hours", 6))
    target_horizon_hours = float(val_cfg.get("target_horizon_hours", 24))
    k_ndcg = int(val_cfg.get("ndcg_k", 10))
    k_recall = int(val_cfg.get("recall_k", 100))

    print(f"[{exp_id}] Строю исторический split на cutoff={cutoff_hours:+.1f}ч ...", flush=True)
    split = build_historical_split(
        history_path,
        catalog,
        cutoff_us,
        request_window_hours=request_window_hours,
        target_horizon_hours=target_horizon_hours,
        target_event_type=val_cfg.get("target_event_type", "first_text_message"),
    )
    print(
        f"  запросов={split.n_requests}, позитивных={split.n_positive_requests}, "
        f"пар запрос-цель={split.n_targets} ({time.time() - t_start:.1f}с)",
        flush=True,
    )

    snapshot_cutoff_hours = cutoff_hours - float(base_cfg["snapshot_lag_hours"])
    snapshot_cutoff_us = int(snapshot_cutoff_hours * US_PER_HOUR)
    print(f"[{exp_id}] Считаю популярность до snapshot_cutoff={snapshot_cutoff_hours:+.1f}ч ...", flush=True)
    item_counts = build_item_event_counts(
        history_path,
        snapshot_cutoff_us,
        event_type=base_cfg.get("score_event_type", "view"),
    )
    group_top = build_group_top_items(
        catalog,
        item_counts,
        top_n_per_group=int(base_cfg.get("top_n_per_group", 1000)),
    )
    group_lists = group_top_to_lists(group_top)
    print(
        f"  item_counts={item_counts.height}, групп={len(group_lists)}, "
        f"top-строк={group_top.height} ({time.time() - t_start:.1f}с)",
        flush=True,
    )

    messaged = load_first_message_pairs(history_path, cutoff_us=cutoff_us)
    positive_requests = split.positive_requests()
    users = positive_requests["user_id"].unique().to_list()
    messaged_dict = messaged_to_dict(messaged, users=users)
    top_k = int(base_cfg.get("top_k_candidates", 100))
    rankings = select_top_by_group_popularity(
        positive_requests, group_lists, messaged_dict, top_k=top_k
    )
    relevant = split.relevant_positive()

    requirements = {
        str(row["request_id"]): (int(row["user_id"]), int(row["anchor_item_id"]))
        for row in positive_requests.select(["request_id", "user_id", "anchor_item_id"]).iter_rows(
            named=True
        )
    }
    metrics = evaluate_queries(
        rankings,
        relevant,
        k_ndcg=k_ndcg,
        k_recall=k_recall,
        total_queries=split.n_requests,
    )
    n_positive = len(relevant)
    hit10 = sum(
        1
        for q, rel in relevant.items()
        if any(it in rel for it in rankings.get(q, [])[:k_ndcg])
    ) / max(n_positive, 1)
    cov100 = sum(
        1
        for q, rel in relevant.items()
        if any(it in rel for it in rankings.get(q, [])[:k_recall])
    ) / max(n_positive, 1)
    avg_candidates = sum(len(rankings.get(q, [])) for q in relevant) / max(n_positive, 1)

    # Проверка инвариантов baseline на позитивных запросах.
    violations = 0
    for q in relevant:
        user, anchor = requirements[q]
        items = rankings.get(q, [])
        if len(items) != len(set(items)):
            violations += 1
        if anchor in items:
            violations += 1
        if messaged_dict.get(user) and any(it in messaged_dict[user] for it in items):
            violations += 1

    avg_targets = split.n_targets / max(split.n_positive_requests, 1)
    results = {
        "experiment_id": exp_id,
        "hypothesis": exp.get("hypothesis"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "validation_cutoff_hours": cutoff_hours,
        "snapshot_cutoff_hours": snapshot_cutoff_hours,
        "baseline": dict(base_cfg),
        "split": {
            "n_requests": int(split.n_requests),
            "n_positive_requests": int(split.n_positive_requests),
            "n_targets": int(split.n_targets),
            "positive_fraction": float(split.n_positive_requests / max(split.n_requests, 1)),
            "avg_targets_per_positive": float(avg_targets),
        },
        "metrics": {
            "ndcg_at_10_mean_positive": float(metrics["ndcg_at_k_mean_positive"]),
            "ndcg_at_10_mean_all": float(metrics["ndcg_at_k_mean_all"]),
            "recall_at_100_mean_positive": float(metrics["recall_at_k_mean_positive"]),
            "recall_at_100_mean_all": float(metrics["recall_at_k_mean_all"]),
            "hit_at_10_positive": float(hit10),
            "coverage_at_100_positive": float(cov100),
            "avg_candidates_positive": float(avg_candidates),
        },
        "constraints": {"violations": int(violations), "checked_queries": int(n_positive)},
        "elapsed_s": float(time.time() - t_start),
    }

    out_dir = run_dir(exp_id, create=True)
    (out_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    qids, ndcg_arr, recall_arr = per_query_scores(
        rankings, relevant, k_ndcg=k_ndcg, k_recall=k_recall, positive_only=True
    )
    pl.DataFrame(
        {
            "request_id": qids,
            "user_id": [requirements[q][0] for q in qids],
            "ndcg": ndcg_arr,
            "recall": recall_arr,
        }
    ).write_parquet(out_dir / "per_query.parquet")
    print(json.dumps(results["metrics"], ensure_ascii=False, indent=2), flush=True)

    if not args.no_update:
        readme_path = Path(args.config).resolve().parent / "README.md"
        if readme_path.exists():
            text = readme_path.read_text(encoding="utf-8")
            text = replace_results_block(text, _results_block(results))
            accepted = (
                results["constraints"]["violations"] == 0
                and results["metrics"]["ndcg_at_10_mean_positive"] > 0
                and results["metrics"]["recall_at_100_mean_positive"] > 0
            )
            text = update_frontmatter(
                text,
                {
                    "status": "done",
                    "decision": "accepted" if accepted else "inconclusive",
                    "val_ndcg": round(results["metrics"]["ndcg_at_10_mean_positive"], 6),
                    "recall_at_100": round(results["metrics"]["recall_at_100_mean_positive"], 6),
                },
            )
            readme_path.write_text(text, encoding="utf-8")
        update_hypotheses_file(
            ROOT / "HYPOTHESES.md", ROOT / "HYPOTHESES.md", ROOT / "configs", check=False
        )

    print(f"Готово за {time.time() - t_start:.1f}с; результаты: {out_dir / 'results.json'}")
    return 0 if violations == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
