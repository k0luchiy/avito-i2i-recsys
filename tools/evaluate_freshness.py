#!/usr/bin/env python3
"""Проверка H-014: свежесть снапшота T0-1ч против T0-6ч на запросах последнего часа.

Пример:
    uv run python tools/evaluate_freshness.py configs/E-20261216-snapshot-freshness/config.py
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

from avito_i2i.candidates import (  # noqa: E402
    build_history_expansion_candidates,
    build_user_history_candidates,
    merge_priority_rankings,
    select_top_by_i2i,
    table_to_rankings,
    user_history_table_to_candidates,
)
from avito_i2i.candidates.history import build_user_history_table  # noqa: E402
from avito_i2i.candidates.expansion import build_history_expansion_table  # noqa: E402
from avito_i2i.core.config import load_config  # noqa: E402
from avito_i2i.core.paths import data_file, run_dir  # noqa: E402
from avito_i2i.data.loaders import load_catalog, load_first_message_pairs  # noqa: E402
from avito_i2i.ranking import (  # noqa: E402
    group_top_to_lists,
    messaged_to_dict,
    select_top_by_group_popularity,
)
from avito_i2i.snapshots import (  # noqa: E402
    build_group_top_items,
    build_i2i_graph_weighted,
    build_item_event_counts,
)
from avito_i2i.tracking.frontmatter import replace_results_block, update_frontmatter  # noqa: E402
from avito_i2i.validation import (  # noqa: E402
    build_historical_split,
    evaluate_queries,
    paired_bootstrap_ci,
)
from avito_i2i.validation.metrics import per_query_scores  # noqa: E402
from avito_i2i.validation.splits import US_PER_HOUR  # noqa: E402
from evaluate import _check_constraints  # noqa: E402
from hypotheses import update_hypotheses_file  # noqa: E402


def _build_rankings_for_snapshot(
    *,
    history_path: Path,
    catalog: pl.DataFrame,
    subset_requests: pl.DataFrame,
    messaged: pl.DataFrame,
    messaged_by_user: dict[int, set[int]],
    hist_rankings: dict[str, list[int]],
    snapshot_cutoff_us: int,
    cfg: dict,
) -> tuple[dict[str, list[int]], dict]:
    top_k = int(cfg.get("top_k_candidates", 100))
    event_weights = cfg.get("event_weights")
    older_w = float(cfg.get("older_window_weight", 0.5))

    counts = build_item_event_counts(history_path, snapshot_cutoff_us, event_type="view")
    loc_keys = ["microcat_id", "region_id", "location_id"]
    loc_top = build_group_top_items(
        catalog, counts, top_n_per_group=int(cfg.get("top_n_per_group", 1000)), group_keys=loc_keys
    )
    loc_lists = group_top_to_lists(loc_top, group_keys=loc_keys)
    loc_rankings = select_top_by_group_popularity(
        subset_requests,
        loc_lists,
        messaged_by_user,
        top_k=top_k,
        key_cols=["anchor_microcat_id", "anchor_region_id", "anchor_location_id"],
    )
    grp_keys = ["microcat_id", "region_id"]
    grp_top = build_group_top_items(
        catalog, counts, top_n_per_group=int(cfg.get("top_n_per_group", 1000)), group_keys=grp_keys
    )
    grp_lists = group_top_to_lists(grp_top, group_keys=grp_keys)
    grp_rankings = select_top_by_group_popularity(
        subset_requests,
        grp_lists,
        messaged_by_user,
        top_k=top_k,
        key_cols=["anchor_microcat_id", "anchor_region_id"],
    )

    anchor_ids = subset_requests["anchor_item_id"].unique().to_list()
    graph = build_i2i_graph_weighted(
        history_path,
        catalog,
        snapshot_cutoff_us,
        window_hours=float(cfg.get("window_hours", 168)),
        max_items_per_user_group=int(cfg.get("max_items_per_user_group", 10)),
        anchor_item_ids=anchor_ids,
        event_weights=event_weights,
        older_window_weight=older_w,
    )
    i2i_rankings = select_top_by_i2i(
        subset_requests,
        graph,
        messaged_by_user,
        top_k=top_k,
        score_col="co_weight",
    )
    exp_table, exp_info = build_history_expansion_table(
        history_path,
        catalog,
        subset_requests,
        messaged,
        cutoff_us=snapshot_cutoff_us,
        snapshot_cutoff_us=snapshot_cutoff_us,
        top_k=top_k,
        history_items_per_request=int(cfg.get("history_items_per_request", 20)),
        window_hours=float(cfg.get("window_hours", 168)),
        max_items_per_user_group=int(cfg.get("max_items_per_user_group", 10)),
        fav_boost=2.0,
        chunk_size=4096,
        graph_version="v2",
        event_weights=event_weights,
        graph_score_col="co_weight",
        older_window_weight=older_w,
    )
    exp_rankings = table_to_rankings(exp_table, rank_col="rank_exp", item_col="item_id", top_k=top_k)

    pool = merge_priority_rankings(
        [hist_rankings, exp_rankings, i2i_rankings, loc_rankings, grp_rankings], top_k=top_k
    )
    info = {
        "graph_edges_anchor": int(graph.height),
        "graph_edges_expansion": int(exp_info.get("graph_edges", 0)),
        "expansion_rows": int(exp_table.height),
        "groups_loc": len(loc_lists),
        "groups_grp": len(grp_lists),
    }
    return pool, info


def _results_block(results: dict) -> str:
    lines = [
        f"_Обновлено автоматически: {results['updated_at']}; артефакты: `artifacts/runs/{results['experiment_id']}`_",
        "",
        f"Подвыборка: запросы с `anchor_view_offset_us > T0 - {results['subset_hours']:g}ч`; "
        f"`S_old = T0 - {results['old_lag_hours']:g}ч`, `S_fresh = T0 - {results['fresh_lag_hours']:g}ч`.",
        "",
        "| Метрика | S_old (T0-6ч) | S_fresh (T0-1ч) | Δ (fresh − old) | 95% CI |",
        "|---|---:|---:|---:|---|",
        f"| запросов с непустым R_q | {results['subset']['n_positive_requests']} | {results['subset']['n_positive_requests']} | — | — |",
        f"| пар запрос–цель | {results['subset']['n_targets']} | {results['subset']['n_targets']} | — | — |",
        f"| Recall@100 (mean_positive) | {results['old']['recall_at_100_mean_positive']:.6f} | {results['fresh']['recall_at_100_mean_positive']:.6f} | {results['diff']['recall']['mean_diff']:+.6f} | [{results['diff']['recall']['ci_low']:+.6f}, {results['diff']['recall']['ci_high']:+.6f}] |",
        f"| NDCG@10 priority (mean_positive) | {results['old']['ndcg_at_10_mean_positive']:.6f} | {results['fresh']['ndcg_at_10_mean_positive']:.6f} | {results['diff']['ndcg']['mean_diff']:+.6f} | [{results['diff']['ndcg']['ci_low']:+.6f}, {results['diff']['ndcg']['ci_high']:+.6f}] |",
        f"| нарушений ограничений (fresh) | — | {results['constraints']['violations']} | — | — |",
        f"| время выполнения, с | — | {results['elapsed_s']:.1f} | — | — |",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--set", action="append", default=None)
    parser.add_argument("--no-update", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.time()
    cfg = load_config(args.config, overrides=args.set)
    exp = cfg.get("experiment", {})
    exp_id = exp.get("id") or Path(args.config).parent.name
    data_cfg = cfg.get("data", {})
    val_cfg = cfg.get("validation", {})
    fr = cfg["freshness"]
    catalog_path = data_file(data_cfg["catalog_filename"])
    history_path = data_file(data_cfg["history_filename"])
    catalog = load_catalog(catalog_path)
    cutoff_hours = float(fr.get("cutoff_hours", -96))
    cutoff_us = int(cutoff_hours * US_PER_HOUR)
    subset_hours = float(fr.get("subset_hours", 1))
    old_lag_hours = float(fr.get("old_lag_hours", 6))
    fresh_lag_hours = float(fr.get("fresh_lag_hours", 1))
    subset_start_us = cutoff_us - int(subset_hours * US_PER_HOUR)
    s_old = cutoff_us - int(old_lag_hours * US_PER_HOUR)
    s_fresh = cutoff_us - int(fresh_lag_hours * US_PER_HOUR)

    split = build_historical_split(
        history_path,
        catalog,
        cutoff_us,
        request_window_hours=float(val_cfg.get("request_window_hours", 6)),
        target_horizon_hours=float(val_cfg.get("target_horizon_hours", 24)),
        target_event_type=val_cfg.get("target_event_type", "first_text_message"),
    )
    positive_all = split.positive_requests()
    subset = positive_all.filter(pl.col("anchor_view_offset_us") > subset_start_us)
    relevant_all = split.relevant_positive()
    relevant_subset = {str(q): relevant_all[str(q)] for q in subset["request_id"].to_list()}
    users = subset["user_id"].unique().to_list()
    messaged = load_first_message_pairs(history_path, cutoff_us=cutoff_us)
    messaged_by_user = messaged_to_dict(messaged, users=users)
    print(
        f"[{exp_id}] subset positive={subset.height}, targets={sum(len(v) for v in relevant_subset.values())}, "
        f"S_old={s_old / US_PER_HOUR:+.1f}ч, S_fresh={s_fresh / US_PER_HOUR:+.1f}ч "
        f"({time.time() - t0:.1f}с)",
        flush=True,
    )
    print("  строю user_history table (одинакова для обоих снапшотов) ...", flush=True)
    hist_table = build_user_history_table(history_path, catalog, subset, messaged)
    hist_rankings = user_history_table_to_candidates(hist_table, top_k=int(fr.get("top_k_candidates", 100)))
    print(f"    history: {hist_table.height} строк ({time.time() - t0:.1f}с)", flush=True)
    del hist_table

    print("  снапшот S_old ...", flush=True)
    old_rankings, old_info = _build_rankings_for_snapshot(
        history_path=history_path,
        catalog=catalog,
        subset_requests=subset,
        messaged=messaged,
        messaged_by_user=messaged_by_user,
        hist_rankings=hist_rankings,
        snapshot_cutoff_us=s_old,
        cfg=fr,
    )
    print(f"    S_old готов ({time.time() - t0:.1f}с): {old_info}", flush=True)
    print("  снапшот S_fresh ...", flush=True)
    fresh_rankings, fresh_info = _build_rankings_for_snapshot(
        history_path=history_path,
        catalog=catalog,
        subset_requests=subset,
        messaged=messaged,
        messaged_by_user=messaged_by_user,
        hist_rankings=hist_rankings,
        snapshot_cutoff_us=s_fresh,
        cfg=fr,
    )
    print(f"    S_fresh готов ({time.time() - t0:.1f}с): {fresh_info}", flush=True)

    k_ndcg = int(val_cfg.get("ndcg_k", 10))
    k_recall = int(val_cfg.get("recall_k", 100))
    old_metrics = evaluate_queries(
        old_rankings, relevant_subset, k_ndcg=k_ndcg, k_recall=k_recall, total_queries=subset.height
    )
    fresh_metrics = evaluate_queries(
        fresh_rankings, relevant_subset, k_ndcg=k_ndcg, k_recall=k_recall, total_queries=subset.height
    )
    qids, old_ndcg, old_recall = per_query_scores(
        old_rankings, relevant_subset, k_ndcg=k_ndcg, k_recall=k_recall, positive_only=True
    )
    _, fresh_ndcg, fresh_recall = per_query_scores(
        fresh_rankings, relevant_subset, k_ndcg=k_ndcg, k_recall=k_recall, positive_only=True
    )
    n_samples = int(val_cfg.get("bootstrap_samples", 2000))
    bseed = int(val_cfg.get("bootstrap_seed", 42))
    diff_recall = paired_bootstrap_ci(fresh_recall, old_recall, n_samples=n_samples, seed=bseed)
    diff_ndcg = paired_bootstrap_ci(fresh_ndcg, old_ndcg, n_samples=n_samples, seed=bseed)
    constraints = _check_constraints(subset, fresh_rankings, catalog, messaged_by_user)

    out_dir = run_dir(exp_id, create=True)
    req_user = {
        str(r["request_id"]): int(r["user_id"]) for r in subset.select(["request_id", "user_id"]).iter_rows(named=True)
    }
    pl.DataFrame(
        {
            "request_id": qids,
            "user_id": [req_user[q] for q in qids],
            "old_ndcg": old_ndcg,
            "fresh_ndcg": fresh_ndcg,
            "old_recall": old_recall,
            "fresh_recall": fresh_recall,
        }
    ).write_parquet(out_dir / "per_query.parquet")

    results = {
        "experiment_id": exp_id,
        "hypothesis": exp.get("hypothesis"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cutoff_hours": cutoff_hours,
        "subset_hours": subset_hours,
        "old_lag_hours": old_lag_hours,
        "fresh_lag_hours": fresh_lag_hours,
        "snapshot_old_hours": s_old / US_PER_HOUR,
        "snapshot_fresh_hours": s_fresh / US_PER_HOUR,
        "subset": {
            "n_positive_requests": int(subset.height),
            "n_targets": int(sum(len(v) for v in relevant_subset.values())),
            "avg_targets": float(sum(len(v) for v in relevant_subset.values()) / max(subset.height, 1)),
        },
        "old_info": old_info,
        "fresh_info": fresh_info,
        "old": {
            "ndcg_at_10_mean_positive": float(old_metrics["ndcg_at_k_mean_positive"]),
            "recall_at_100_mean_positive": float(old_metrics["recall_at_k_mean_positive"]),
        },
        "fresh": {
            "ndcg_at_10_mean_positive": float(fresh_metrics["ndcg_at_k_mean_positive"]),
            "recall_at_100_mean_positive": float(fresh_metrics["recall_at_k_mean_positive"]),
        },
        "diff": {"recall": diff_recall, "ndcg": diff_ndcg},
        "constraints": constraints,
        "elapsed_s": float(time.time() - t0),
    }
    (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"old": results["old"], "fresh": results["fresh"], "diff": results["diff"]}, ensure_ascii=False, indent=2), flush=True)

    if not args.no_update:
        readme_path = Path(args.config).resolve().parent / "README.md"
        if readme_path.exists():
            text = readme_path.read_text(encoding="utf-8")
            text = replace_results_block(text, _results_block(results))
            accepted = (
                constraints["violations"] == 0
                and diff_recall["mean_diff"] > 0
                and diff_recall["ci_low"] > 0
            )
            rejected = diff_recall["ci_high"] <= 0
            updates = {
                "status": "done",
                "decision": "accepted" if accepted else ("rejected" if rejected else "inconclusive"),
                "val_ndcg": round(results["fresh"]["ndcg_at_10_mean_positive"], 6),
                "recall_at_100": round(results["fresh"]["recall_at_100_mean_positive"], 6),
                "delta": round(diff_recall["mean_diff"], 6),
                "delta_ci95": [round(diff_recall["ci_low"], 6), round(diff_recall["ci_high"], 6)],
            }
            text = update_frontmatter(text, updates)
            readme_path.write_text(text, encoding="utf-8")
        update_hypotheses_file(ROOT / "HYPOTHESES.md", ROOT / "HYPOTHESES.md", ROOT / "configs", check=False)

    print(f"Готово за {time.time() - t0:.1f}с; результаты: {out_dir}", flush=True)
    return 0 if constraints["violations"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
