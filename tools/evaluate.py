#!/usr/bin/env python3
"""Оценка кандидатогенерации на исторической отсечке.

Поддерживает `candidates.kind`:
- `location_popularity` — популярность в `(microcat_id, region_id, location_id)`;
- `group_popularity` — популярность в `(microcat_id, region_id)`;
- `user_history` — прямая история пользователя (`view`/`favorite` до запроса);
- `anchor_i2i` — co-visitation соседи anchor на снапшоте;
- `union_priority` — приоритетное объединение нескольких источников.

Пример:
    uv run python tools/evaluate.py configs/E-.../config.py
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
    merge_weighted_rrf,
    rerank_pool_by_weighted_rrf,
    select_top_by_i2i,
)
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
    build_i2i_graph,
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
from hypotheses import update_hypotheses_file  # noqa: E402

SINGLE_KINDS = (
    "location_popularity",
    "group_popularity",
    "user_history",
    "history_expansion",
    "anchor_i2i",
)
ALL_KINDS = SINGLE_KINDS + ("union_priority",)


def _format_comparison(comparison: dict | None) -> list[str]:
    if not comparison:
        return []
    nd = comparison["ndcg"]
    rc = comparison["recall"]
    return [
        "",
        f"Сравнение с `{comparison['baseline_id']}` (парный бутстреп, n={nd['n']}):",
        "",
        "| Метрика | Δ (наша − baseline) | 95% CI | p(Δ≤0) |",
        "|---|---:|---|---:|",
        f"| NDCG@10 | {nd['mean_diff']:+.6f} | [{nd['ci_low']:+.6f}, {nd['ci_high']:+.6f}] | {nd['p_le_0']:.4f} |",
        f"| Recall@100 | {rc['mean_diff']:+.6f} | [{rc['ci_low']:+.6f}, {rc['ci_high']:+.6f}] | {rc['p_le_0']:.4f} |",
    ]


def _results_block(results: dict) -> str:
    split = results["split"]
    metrics = results["metrics"]
    cand = results["candidates"]
    lines = [
        f"_Обновлено автоматически: {results['updated_at']}; артефакты: `artifacts/runs/{results['experiment_id']}`_",
        "",
        f"Источник кандидатов: `{cand['kind']}`; cutoff `{results['validation_cutoff_hours']:+.1f}ч`.",
        "",
        "| Метрика | Значение |",
        "|---|---:|",
        f"| запросов в окне валидации | {split['n_requests']} |",
        f"| запросов с непустым R_q | {split['n_positive_requests']} ({split['positive_fraction']:.4f}) |",
        f"| пар запрос–цель | {split['n_targets']} |",
        f"| **NDCG@10 (mean_positive)** | **{metrics['ndcg_at_10_mean_positive']:.6f}** |",
        f"| NDCG@10 (mean_all) | {metrics['ndcg_at_10_mean_all']:.6f} |",
        f"| **Recall@100 кандидатогенерации (mean_positive)** | **{metrics['recall_at_100_mean_positive']:.6f}** |",
        f"| Recall@100 (mean_all) | {metrics['recall_at_100_mean_all']:.6f} |",
        f"| hit@10 | {metrics['hit_at_10_positive']:.4f} |",
        f"| покрытие top-100 | {metrics['coverage_at_100_positive']:.4f} |",
        f"| среднее число кандидатов на позитивный запрос | {metrics['avg_candidates_positive']:.1f} |",
        f"| нарушений ограничений | {results['constraints']['violations']} |",
        f"| время выполнения, с | {results['elapsed_s']:.1f} |",
    ]
    lines.extend(_format_comparison(results.get("comparison")))
    return "\n".join(lines)


def _check_constraints(
    positive_requests: pl.DataFrame,
    rankings: dict[str, list[int]],
    catalog: pl.DataFrame,
    messaged_by_user: dict[int, set[int]],
) -> dict[str, int]:
    """Проверить ограничения выдачи на всех ранжированных запросах."""
    req_info = {
        str(row["request_id"]): (
            int(row["user_id"]),
            int(row["anchor_item_id"]),
            int(row["anchor_microcat_id"]),
            int(row["anchor_region_id"]),
        )
        for row in positive_requests.select(
            ["request_id", "user_id", "anchor_item_id", "anchor_microcat_id", "anchor_region_id"]
        ).iter_rows(named=True)
    }
    bad = {"anchor": 0, "duplicate": 0, "messaged": 0, "too_many": 0}
    rows_req: list[str] = []
    rows_item: list[int] = []
    for q, items in rankings.items():
        user, anchor, _, _ = req_info[q]
        if len(items) > 100:
            bad["too_many"] += 1
        if len(items) != len(set(items)):
            bad["duplicate"] += 1
        if anchor in items:
            bad["anchor"] += 1
        msgs = messaged_by_user.get(user)
        if msgs and any(it in msgs for it in items):
            bad["messaged"] += 1
        rows_req.extend([q] * len(items))
        rows_item.extend(items)
    if not rows_item:
        bad.update({"missing_catalog": 0, "group_mismatch": 0})
        bad["violations"] = sum(v for k, v in bad.items() if k != "violations")
        return bad
    cand = pl.DataFrame({"request_id": rows_req, "item_id": rows_item})
    req_attr = positive_requests.select(
        ["request_id", "anchor_microcat_id", "anchor_region_id"]
    )
    cat = (
        catalog.select(["item_id", "microcat_id", "region_id"])
        .rename({"microcat_id": "c_mc", "region_id": "c_reg"})
        .with_columns(pl.lit(True).alias("_cat_present"))
    )
    j = cand.join(req_attr, on="request_id", how="left").join(cat, on="item_id", how="left")
    bad["missing_catalog"] = int(j["_cat_present"].is_null().sum())
    bad["group_mismatch"] = int(
        j.filter(
            pl.col("_cat_present").is_not_null()
            & (
                pl.col("c_mc").is_null()
                | pl.col("c_reg").is_null()
                | (pl.col("c_mc") != pl.col("anchor_microcat_id"))
                | (pl.col("c_reg") != pl.col("anchor_region_id"))
            )
        ).height
    )
    bad["violations"] = sum(v for k, v in bad.items() if k != "violations")
    return bad


class _SourceBuilders:
    """Кэширует тяжёлые снапшоты (counts, group_top, graph) в рамках одного запуска."""

    def __init__(self, history_path: Path, catalog: pl.DataFrame):
        self.history_path = history_path
        self.catalog = catalog
        self._counts: dict[tuple[int, str], pl.DataFrame] = {}
        self._group_top: dict[tuple, pl.DataFrame] = {}
        self._group_lists: dict[tuple, dict] = {}
        self._graphs: dict[tuple, pl.DataFrame] = {}

    def counts(
        self,
        snapshot_cutoff_us: int,
        event_type: str,
        window_hours: float | None = None,
    ) -> pl.DataFrame:
        key = (
            int(snapshot_cutoff_us),
            event_type,
            None if window_hours is None else float(window_hours),
        )
        if key not in self._counts:
            self._counts[key] = build_item_event_counts(
                self.history_path,
                snapshot_cutoff_us,
                event_type=event_type,
                window_hours=window_hours,
            )
        return self._counts[key]

    def group_lists(
        self,
        snapshot_cutoff_us: int,
        event_type: str,
        group_keys: list[str],
        top_n_per_group: int,
        window_hours: float | None = None,
    ):
        key = (
            int(snapshot_cutoff_us),
            event_type,
            tuple(group_keys),
            int(top_n_per_group),
            None if window_hours is None else float(window_hours),
        )
        if key not in self._group_top:
            counts = self.counts(snapshot_cutoff_us, event_type, window_hours)
            top = build_group_top_items(
                self.catalog,
                counts,
                top_n_per_group=top_n_per_group,
                group_keys=group_keys,
            )
            self._group_top[key] = top
            self._group_lists[key] = group_top_to_lists(top, group_keys=group_keys)
        return self._group_lists[key], self._group_top[key]

    def graph(
        self,
        snapshot_cutoff_us: int,
        window_hours: float,
        max_items_per_user_group: int,
        anchor_ids: list[int],
    ) -> pl.DataFrame:
        key = (
            int(snapshot_cutoff_us),
            float(window_hours),
            int(max_items_per_user_group),
            tuple(sorted({int(x) for x in anchor_ids})),
        )
        if key not in self._graphs:
            self._graphs[key] = build_i2i_graph(
                self.history_path,
                self.catalog,
                snapshot_cutoff_us,
                window_hours=window_hours,
                max_items_per_user_group=max_items_per_user_group,
                anchor_item_ids=anchor_ids,
            )
        return self._graphs[key]


def _popularity_rankings(
    builders: _SourceBuilders,
    positive_requests: pl.DataFrame,
    messaged_by_user: dict[int, set[int]],
    cutoff_us: int,
    src: dict,
    top_k: int,
):
    lag = float(src.get("snapshot_lag_hours", 6))
    snapshot_cutoff_us = cutoff_us - int(lag * US_PER_HOUR)
    if src["kind"] == "location_popularity":
        group_keys = ["microcat_id", "region_id", "location_id"]
        key_cols = ["anchor_microcat_id", "anchor_region_id", "anchor_location_id"]
    else:
        group_keys = ["microcat_id", "region_id"]
        key_cols = ["anchor_microcat_id", "anchor_region_id"]
    win_raw = src.get("score_window_hours")
    window_hours = None if win_raw in (None, 0, "0") else float(win_raw)
    lists, top = builders.group_lists(
        snapshot_cutoff_us,
        src.get("score_event_type", "view"),
        group_keys,
        int(src.get("top_n_per_group", 1000)),
        window_hours=window_hours,
    )
    rankings = select_top_by_group_popularity(
        positive_requests,
        lists,
        messaged_by_user,
        top_k=top_k,
        key_cols=key_cols,
    )
    info = {
        "kind": src["kind"],
        "snapshot_cutoff_hours": (snapshot_cutoff_us / US_PER_HOUR),
        "groups": int(len(lists)),
        "group_top_rows": int(top.height),
    }
    return rankings, info


def _build_source(
    src: dict,
    *,
    builders: _SourceBuilders,
    positive_requests: pl.DataFrame,
    messaged: pl.DataFrame,
    messaged_by_user: dict[int, set[int]],
    cutoff_us: int,
    top_k: int,
):
    kind = src.get("kind")
    if kind in ("location_popularity", "group_popularity"):
        return _popularity_rankings(
            builders, positive_requests, messaged_by_user, cutoff_us, src, top_k
        )
    if kind == "user_history":
        rankings = build_user_history_candidates(
            builders.history_path,
            builders.catalog,
            positive_requests,
            messaged,
            top_k=top_k,
            fav_weight=float(src.get("fav_weight", 5.0)),
            recency_weight=float(src.get("recency_weight", 3.0)),
            count_weight=float(src.get("count_weight", 1.0)),
        )
        return rankings, {"kind": kind, "requests_with_candidates": len(rankings)}
    if kind == "history_expansion":
        rankings, info = build_history_expansion_candidates(
            builders.history_path,
            builders.catalog,
            positive_requests,
            messaged,
            cutoff_us=cutoff_us,
            top_k=top_k,
            history_items_per_request=int(src.get("history_items_per_request", 20)),
            snapshot_lag_hours=float(src.get("snapshot_lag_hours", 6)),
            window_hours=float(src.get("window_hours", 168)),
            max_items_per_user_group=int(src.get("max_items_per_user_group", 10)),
            fav_boost=float(src.get("fav_boost", 2.0)),
            chunk_size=int(src.get("chunk_size", 4096)),
            graph_version=str(src.get("graph_version", "v1")),
            event_weights=src.get("event_weights"),
            graph_score_col=str(src.get("graph_score_col", "co_count")),
            older_window_weight=float(src.get("older_window_weight", 0.0)),
        )
        return rankings, {"kind": kind, **info}
    if kind == "anchor_i2i":
        lag = float(src.get("snapshot_lag_hours", 6))
        snapshot_cutoff_us = cutoff_us - int(lag * US_PER_HOUR)
        anchor_ids = positive_requests["anchor_item_id"].unique().to_list()
        gv = str(src.get("graph_version", "v1"))
        if gv == "v2":
            graph = build_i2i_graph_weighted(
                builders.history_path,
                builders.catalog,
                snapshot_cutoff_us,
                window_hours=float(src.get("window_hours", 168.0)),
                max_items_per_user_group=int(src.get("max_items_per_user_group", 10)),
                anchor_item_ids=anchor_ids,
                event_weights=src.get("event_weights"),
                older_window_weight=float(src.get("older_window_weight", 0.0)),
            )
        else:
            graph = builders.graph(
                snapshot_cutoff_us,
                float(src.get("window_hours", 168.0)),
                int(src.get("max_items_per_user_group", 10)),
                anchor_ids,
            )
        score_col = str(src.get("graph_score_col", "co_weight" if gv == "v2" else "co_count"))
        if score_col not in graph.columns:
            score_col = "co_count" if "co_count" in graph.columns else graph.columns[-1]
        rankings = select_top_by_i2i(
            positive_requests, graph, messaged_by_user, top_k=top_k, score_col=score_col
        )
        info = {
            "kind": kind,
            "snapshot_cutoff_hours": snapshot_cutoff_us / US_PER_HOUR,
            "graph_edges": int(graph.height),
            "anchors_with_neighbors": int(graph["anchor_item_id"].n_unique())
            if graph.height
            else 0,
        }
        return rankings, info
    raise ValueError(f"Неизвестный kind источника: {kind!r}")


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
    cand_cfg = cfg.get("candidates")
    ranking_cfg = cfg.get("ranking", {})
    if not isinstance(cand_cfg, dict):
        raise SystemExit("В конфиге нет секции candidates")
    kind = cand_cfg.get("kind")
    if kind not in ALL_KINDS:
        raise SystemExit(f"Неизвестный candidates.kind: {kind!r}")

    catalog_path = data_file(data_cfg["catalog_filename"])
    history_path = data_file(data_cfg["history_filename"])
    catalog = load_catalog(catalog_path)
    builders = _SourceBuilders(history_path, catalog)

    cutoff_hours = float(cand_cfg.get("cutoff_hours", -96))
    cutoff_us = int(cutoff_hours * US_PER_HOUR)
    request_window_hours = float(val_cfg.get("request_window_hours", 6))
    target_horizon_hours = float(val_cfg.get("target_horizon_hours", 24))
    k_ndcg = int(val_cfg.get("ndcg_k", 10))
    k_recall = int(val_cfg.get("recall_k", 100))
    top_k = int(ranking_cfg.get("top_k_candidates", cand_cfg.get("top_k_candidates", 100)))

    print(f"[{exp_id}] split T0={cutoff_hours:+.1f}ч, kind={kind} ...", flush=True)
    split = build_historical_split(
        history_path,
        catalog,
        cutoff_us,
        request_window_hours=request_window_hours,
        target_horizon_hours=target_horizon_hours,
        target_event_type=val_cfg.get("target_event_type", "first_text_message"),
    )
    positive_requests = split.positive_requests()
    relevant = split.relevant_positive()
    users = positive_requests["user_id"].unique().to_list()
    messaged = load_first_message_pairs(history_path, cutoff_us=cutoff_us)
    messaged_by_user = messaged_to_dict(messaged, users=users)
    print(
        f"  запросов={split.n_requests}, позитивных={split.n_positive_requests}, "
        f"целей={split.n_targets} ({time.time() - t_start:.1f}с)",
        flush=True,
    )

    extra_info: dict = {}
    if kind in SINGLE_KINDS:
        rankings, info = _build_source(
            cand_cfg,
            builders=builders,
            positive_requests=positive_requests,
            messaged=messaged,
            messaged_by_user=messaged_by_user,
            cutoff_us=cutoff_us,
            top_k=top_k,
        )
        extra_info = info
    else:  # union_priority
        sources = cand_cfg.get("sources")
        if not sources:
            raise SystemExit("union_priority требует непустой candidates.sources")
        source_rankings = []
        source_infos = []
        for idx, src in enumerate(sources):
            src_kind = src.get("kind")
            if src_kind not in SINGLE_KINDS:
                raise SystemExit(f"Неизвестный kind источника [{idx}]: {src_kind!r}")
            src_top_k = int(src.get("top_k_candidates", top_k))
            r, info = _build_source(
                src,
                builders=builders,
                positive_requests=positive_requests,
                messaged=messaged,
                messaged_by_user=messaged_by_user,
                cutoff_us=cutoff_us,
                top_k=src_top_k,
            )
            source_rankings.append(r)
            source_infos.append(info)
            print(f"  источник {idx} {src_kind}: готов ({time.time() - t_start:.1f}с)", flush=True)
        pool = merge_priority_rankings(source_rankings, top_k=top_k)
        merge_cfg = cand_cfg.get("merge", {"kind": "priority"})
        merge_kind = merge_cfg.get("kind", "priority")
        if merge_kind == "priority":
            rankings = pool
        elif merge_kind == "weighted_rrf":
            weights = merge_cfg.get("weights")
            if weights is None:
                raise SystemExit("weighted_rrf требует candidates.merge.weights")
            rankings = rerank_pool_by_weighted_rrf(
                pool,
                source_rankings,
                [float(w) for w in weights],
                rrf_k=float(merge_cfg.get("rrf_k", 60.0)),
                top_k=top_k,
            )
        elif merge_kind == "weighted_rrf_pool":
            weights = merge_cfg.get("weights")
            if weights is None:
                raise SystemExit("weighted_rrf_pool требует candidates.merge.weights")
            rankings = merge_weighted_rrf(
                source_rankings,
                [float(w) for w in weights],
                rrf_k=float(merge_cfg.get("rrf_k", 60.0)),
                top_k=top_k,
            )
        else:
            raise SystemExit(f"Неизвестный candidates.merge.kind: {merge_kind!r}")
        extra_info = {"sources": source_infos, "merge": dict(merge_cfg)}

    print(f"  кандидаты построены ({time.time() - t_start:.1f}с): {extra_info}", flush=True)
    metrics = evaluate_queries(
        rankings,
        relevant,
        k_ndcg=k_ndcg,
        k_recall=k_recall,
        total_queries=split.n_requests,
    )
    n_positive = len(relevant)
    hit10 = sum(
        1 for q, rel in relevant.items() if any(it in rel for it in rankings.get(q, [])[:k_ndcg])
    ) / max(n_positive, 1)
    cov100 = sum(
        1 for q, rel in relevant.items() if any(it in rel for it in rankings.get(q, [])[:k_recall])
    ) / max(n_positive, 1)
    avg_candidates = sum(len(rankings.get(q, [])) for q in relevant) / max(n_positive, 1)

    constraints = _check_constraints(positive_requests, rankings, catalog, messaged_by_user)

    out_dir = run_dir(exp_id, create=True)
    qids, ndcg_arr, recall_arr = per_query_scores(
        rankings, relevant, k_ndcg=k_ndcg, k_recall=k_recall, positive_only=True
    )
    req_info_user = {
        str(row["request_id"]): int(row["user_id"])
        for row in positive_requests.select(["request_id", "user_id"]).iter_rows(named=True)
    }
    pq = pl.DataFrame(
        {
            "request_id": qids,
            "user_id": [req_info_user[q] for q in qids],
            "ndcg": ndcg_arr,
            "recall": recall_arr,
        }
    )
    pq.write_parquet(out_dir / "per_query.parquet")

    comparison = None
    baseline_id = exp.get("baseline")
    if baseline_id:
        base_pq_path = run_dir(str(baseline_id)) / "per_query.parquet"
        if base_pq_path.exists():
            base_pq = pl.read_parquet(base_pq_path).select(
                ["request_id", pl.col("ndcg").alias("b_ndcg"), pl.col("recall").alias("b_recall")]
            )
            joined = pq.join(base_pq, on="request_id", how="inner").sort("request_id")
            if joined.height > 0:
                n_samples = int(val_cfg.get("bootstrap_samples", 2000))
                seed = int(val_cfg.get("bootstrap_seed", 42))
                comparison = {
                    "baseline_id": str(baseline_id),
                    "n_common": int(joined.height),
                    "ndcg": paired_bootstrap_ci(
                        joined["ndcg"].to_numpy(),
                        joined["b_ndcg"].to_numpy(),
                        n_samples=n_samples,
                        seed=seed,
                    ),
                    "recall": paired_bootstrap_ci(
                        joined["recall"].to_numpy(),
                        joined["b_recall"].to_numpy(),
                        n_samples=n_samples,
                        seed=seed,
                    ),
                }
        else:
            print(f"WARN: нет per_query.parquet у baseline {baseline_id}: {base_pq_path}", flush=True)

    results = {
        "experiment_id": exp_id,
        "hypothesis": exp.get("hypothesis"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "validation_cutoff_hours": cutoff_hours,
        "candidates": dict(cand_cfg),
        "extra_info": extra_info,
        "split": {
            "n_requests": int(split.n_requests),
            "n_positive_requests": int(split.n_positive_requests),
            "n_targets": int(split.n_targets),
            "positive_fraction": float(split.n_positive_requests / max(split.n_requests, 1)),
            "avg_targets_per_positive": float(split.n_targets / max(split.n_positive_requests, 1)),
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
        "constraints": constraints,
        "comparison": comparison,
        "elapsed_s": float(time.time() - t_start),
    }
    (out_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(results["metrics"], ensure_ascii=False, indent=2), flush=True)
    if comparison:
        print(
            "vs baseline:",
            "NDCG",
            comparison["ndcg"],
            "\n           Recall",
            comparison["recall"],
            flush=True,
        )

    if not args.no_update:
        readme_path = Path(args.config).resolve().parent / "README.md"
        if readme_path.exists():
            text = readme_path.read_text(encoding="utf-8")
            text = replace_results_block(text, _results_block(results))
            updates: dict = {
                "status": "done",
                "val_ndcg": round(results["metrics"]["ndcg_at_10_mean_positive"], 6),
                "recall_at_100": round(results["metrics"]["recall_at_100_mean_positive"], 6),
            }
            if comparison:
                nd = comparison["ndcg"]
                rc = comparison["recall"]
                updates["delta"] = round(nd["mean_diff"], 6)
                updates["delta_ci95"] = [round(nd["ci_low"], 6), round(nd["ci_high"], 6)]
                accepted = (
                    constraints["violations"] == 0
                    and nd["mean_diff"] > 0
                    and nd["ci_low"] > 0
                    and rc["mean_diff"] > 0
                    and rc["ci_low"] > 0
                )
                rejected = nd["ci_high"] <= 0
                updates["decision"] = (
                    "accepted" if accepted else ("rejected" if rejected else "inconclusive")
                )
            text = update_frontmatter(text, updates)
            readme_path.write_text(text, encoding="utf-8")
        update_hypotheses_file(
            ROOT / "HYPOTHESES.md", ROOT / "HYPOTHESES.md", ROOT / "configs", check=False
        )

    print(f"Готово за {time.time() - t_start:.1f}с; результаты: {out_dir}", flush=True)
    return 0 if constraints["violations"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
