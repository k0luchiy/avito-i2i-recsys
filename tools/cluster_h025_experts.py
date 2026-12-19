#!/usr/bin/env python3
"""H-025: source-specialized эксперты + stacking на кэше H-012 (кластер, numpy+pyarrow)."""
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

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402

from avito_i2i.core.config import load_config  # noqa: E402
from cluster_eval_lib import (  # noqa: E402
    build_folds_and_samples,
    compare_with_baseline,
    compute_per_query_metrics,
    load_pool,
    save_per_query,
    summarize_metrics,
    top10_hit_set,
    within_query_percentile,
)

EXPERTS = [
    dict(name="exp_history", block="history", objective="lambdarank", rounds=200, lr=0.05, leaves=31),
    dict(name="exp_graph", block="graph", objective="lambdarank", rounds=200, lr=0.05, leaves=31),
    dict(name="exp_pop", block="pop", objective="lambdarank", rounds=200, lr=0.05, leaves=31),
    dict(name="exp_context", block="context", objective="binary", rounds=150, lr=0.05, leaves=15),
    dict(name="full_binary", block="all", objective="binary", rounds=250, lr=0.04, leaves=63),
    dict(name="full_lambdarank", block="all", objective="lambdarank", rounds=250, lr=0.04, leaves=63),
]
CONTEXT_COLS = [
    "hist_pool_size",
    "n_sources",
    "n_strong_sources",
    "n_hist_i2i_exp",
    "rr_max",
    "rr_sum",
    "rr_loc",
    "rr_grp",
    "q_item_pop_mean",
    "q_item_pop_std",
    "q_item_pop_rank_pct",
    "q_hist_candidates",
    "q_exp_candidates",
    "q_i2i_candidates",
    "in_hist",
    "in_exp",
    "in_i2i",
    "in_loc",
    "in_grp",
]
CONTEXT_FEATURE_NAMES = {
    "n_sources",
    "n_strong_sources",
    "n_hist_i2i_exp",
    "hist_rank_pct",
    "rr_hist",
    "rr_exp",
    "rr_i2i",
    "rr_loc",
    "rr_grp",
    "rr_max",
    "rr_sum",
    "q_item_pop_mean",
    "q_item_pop_std",
    "q_item_pop_rank_pct",
    "item_pop_z_q",
    "hist_score_rank_pct_q",
    "exp_score_rank_pct_q",
    "i2i_weight_rank_pct_q",
    "hist_score_diff_qmean",
    "exp_score_diff_qmean",
    "i2i_weight_diff_qmean",
    "q_hist_candidates",
    "q_exp_candidates",
    "q_i2i_candidates",
}


HISTORY_BLOCK_NAMES = {
    "in_hist", "rank_hist", "hist_score", "hist_n_events", "hist_n_fav",
    "hist_age_h", "hist_pool_size", "hist_n_view", "hist_age_view_h",
    "hist_age_fav_h", "hist_first_age_h", "hist_span_h", "hist_fav_flag",
    "rank_hist_capped", "hist_score_per_event",
}
GRAPH_BLOCK_NAMES = {
    "in_exp", "rank_exp", "exp_score", "exp_support", "exp_max_cnt",
    "in_i2i", "rank_i2i", "i2i_co_count", "i2i_co_weight",
    "exp_score_per_hist", "exp_score_per_support", "rank_exp_capped",
    "rank_i2i_capped", "i2i_norm_pop", "i2i_norm_item_pop",
    "i2i_weight_per_count", "exp_per_support_pop", "i2i_x_exp",
}
POP_BLOCK_NAMES = {
    "in_loc", "rank_loc", "in_grp", "rank_grp", "item_popularity",
    "anchor_popularity", "loc_match", "item_views_all", "item_views_24h",
    "item_favs_all", "item_msgs_all", "item_age_last_h", "item_age_first_h",
    "item_share_24h", "anchor_views_all", "anchor_views_24h",
    "anchor_favs_all", "anchor_msgs_all", "anchor_age_last_h",
    "anchor_age_first_h", "anchor_share_24h", "log_pop", "pop_vs_anchor",
    "item_msg_rate", "item_fav_rate", "anchor_msg_rate", "anchor_fav_rate",
    "msg_rate_vs_anchor", "fav_rate_vs_anchor", "views_per_hour",
    "views24_ratio_smooth", "item_msg_per_view_anchor",
}
CROSS_CONTEXT_NAMES = {
    "hist_x_exp", "i2i_x_hist", "exp_per_hist_pop", "hist_x_loc",
}


def _blocks(feature_cols: list[str]) -> dict[str, list[str]]:
    history: list[str] = []
    graph: list[str] = []
    pop: list[str] = []
    context: list[str] = []
    seen_dup: set[str] = set()
    for c in feature_cols:
        # in_hist_x_loc и hist_x_loc — полные дубли; не дублируем в одном эксперте.
        if c == "in_hist_x_loc" and "hist_x_loc" in feature_cols:
            continue
        if c in seen_dup:
            continue
        seen_dup.add(c)
        if c in CONTEXT_FEATURE_NAMES or c in CROSS_CONTEXT_NAMES:
            context.append(c)
        elif c in HISTORY_BLOCK_NAMES:
            history.append(c)
        elif c in GRAPH_BLOCK_NAMES:
            graph.append(c)
        elif c in POP_BLOCK_NAMES:
            pop.append(c)
        else:
            # Новые/неизвестные признаки не смешиваем с history/graph/pop.
            context.append(c)
    return {"history": history, "graph": graph, "pop": pop, "context": context, "all": list(feature_cols)}


def _params(objective: str, spec: dict, n_jobs: int, seed: int) -> dict:
    params = {
        "objective": objective,
        "metric": "ndcg" if objective == "lambdarank" else "binary_logloss",
        "learning_rate": float(spec["lr"]),
        "num_leaves": int(spec["leaves"]),
        "min_child_samples": 50 if int(spec["leaves"]) > 20 else 100,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "n_jobs": n_jobs,
        "verbosity": -1,
        "seed": seed,
    }
    if objective == "lambdarank":
        params.update({"ndcg_eval_at": [10], "label_gain": [0, 1]})
    return params


def _train_expert(
    X: np.ndarray,
    y: np.ndarray,
    fold_samples: dict,
    objective: str,
    spec: dict,
    *,
    n_jobs: int,
    seed: int,
    n_folds: int,
) -> np.ndarray:
    oof = np.zeros(len(y), dtype=np.float32)
    params = _params(objective, spec, n_jobs, seed)
    for fold in range(n_folds):
        tr_idx, tr_y, tr_q, group_sizes, va_idx = fold_samples[fold]
        if objective == "lambdarank":
            dtrain = lgb.Dataset(X[tr_idx], label=tr_y, group=group_sizes, free_raw_data=True)
        else:
            dtrain = lgb.Dataset(X[tr_idx], label=tr_y, free_raw_data=True)
        model = lgb.train(params, dtrain, num_boost_round=int(spec["rounds"]))
        oof[va_idx] = model.predict(X[va_idx]).astype(np.float32)
    return oof


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--meta", default=None)
    parser.add_argument("--val-requests", default=None)
    parser.add_argument("--val-targets", default=None)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args(argv)

    t0 = time.time()
    cfg = load_config(args.config) if args.config else {}
    paths_cfg = cfg.get("paths", {})
    run_cfg = cfg.get("run", {})

    def resolve(value: str | None, key: str, default: str) -> Path:
        p = Path(value or paths_cfg.get(key, default))
        return p if p.is_absolute() else ROOT / p

    cache_path = resolve(args.cache, "cache", "artifacts/cluster_cache/pool_v3.parquet")
    meta_path = resolve(args.meta, "meta", str(cache_path) + ".meta.json")
    val_requests = resolve(args.val_requests, "val_requests", "artifacts/cluster_upload/val_requests.parquet")
    val_targets = resolve(args.val_targets, "val_targets", "artifacts/cluster_upload/val_targets.parquet")
    baseline = resolve(args.baseline, "baseline_per_query", "artifacts/cluster_cache/per_query.parquet")
    out_dir = resolve(args.out_dir, "output_dir", "artifacts/cluster_runs/E-20261217-source-experts")
    out_dir.mkdir(parents=True, exist_ok=True)

    n_folds = 2 if args.smoke else int(run_cfg.get("n_folds", 5))
    max_neg = 2 if args.smoke else int(run_cfg.get("max_neg", 50))
    n_jobs = int(args.n_jobs or run_cfg.get("n_jobs", 12))
    seed = int(run_cfg.get("seed", 42))
    bootstrap_samples = int(run_cfg.get("bootstrap_samples", 2000))
    bootstrap_seed = int(run_cfg.get("bootstrap_seed", 42))

    print(
        f"[h025] cache={cache_path} folds={n_folds} max_neg={max_neg} jobs={n_jobs} smoke={args.smoke}",
        flush=True,
    )
    pool = load_pool(cache_path, meta_path=meta_path)
    feature_cols = list(pool.feature_cols)
    fold_arr, fold_samples = build_folds_and_samples(
        pool, val_requests, n_folds=n_folds, max_neg=max_neg, seed=seed
    )
    print(
        f"[h025] pool={pool.nrows} rows, queries={pool.nq}, features={len(feature_cols)} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )

    y = pool.rel
    X_all = pool.X
    blocks = _blocks(feature_cols)
    print("[h025] blocks:", {k: len(v) for k, v in blocks.items()}, flush=True)

    experts_oof: dict[str, np.ndarray] = {}
    expert_metrics: dict[str, dict] = {}
    for spec in EXPERTS:
        spec_run = dict(spec)
        if args.smoke:
            spec_run["rounds"] = 5
        name = spec_run["name"]
        feats = blocks[spec_run["block"]]
        if not feats:
            print(f"[h025] skip {name}: empty block", flush=True)
            continue
        if spec_run["block"] == "all":
            X = X_all
        else:
            col_idx = [feature_cols.index(c) for c in feats]
            X = np.ascontiguousarray(X_all[:, col_idx])
        ts = time.time()
        oof = _train_expert(
            X,
            y,
            fold_samples,
            spec_run["objective"],
            spec_run,
            n_jobs=n_jobs,
            seed=seed + len(experts_oof) + 1,
            n_folds=n_folds,
        )
        experts_oof[name] = oof
        pq_metrics = compute_per_query_metrics(pool, val_targets, val_requests, oof)
        expert_metrics[name] = {
            "summary": summarize_metrics(pq_metrics),
            "comparison_vs_baseline": compare_with_baseline(
                pq_metrics, baseline, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed
            ),
            "n_features": len(feats),
            "elapsed_s": float(time.time() - ts),
        }
        print(
            f"[h025] expert {name} ({len(feats)} feats): "
            f"NDCG={expert_metrics[name]['summary']['ndcg_at_10_mean_positive']:.6f}, "
            f"Recall@100={expert_metrics[name]['summary']['recall_at_100_mean_positive']:.6f} "
            f"({time.time() - ts:.1f}s)",
            flush=True,
        )

    # ---------- stacking ----------
    feat_idx = pool.feature_index()
    pct_cols: list[str] = []
    meta_blocks: list[np.ndarray] = []
    for name, oof in experts_oof.items():
        pct = within_query_percentile(pool, oof)
        meta_blocks.append(pct.astype(np.float32))
        pct_cols.append(f"{name}_pct")
    ctx_names = [c for c in CONTEXT_COLS if c in feat_idx]
    for c in ctx_names:
        meta_blocks.append(X_all[:, feat_idx[c]])
    meta_feature_cols = pct_cols + ctx_names
    X_meta = np.column_stack(meta_blocks).astype(np.float32)
    print(f"[h025] meta features={len(meta_feature_cols)} ({time.time() - t0:.1f}s)", flush=True)

    expert_blocks = {spec["name"]: spec["block"] for spec in EXPERTS}
    pct_by_name = {name: within_query_percentile(pool, experts_oof[name]) for name in experts_oof}
    source_expert_names = [
        name for name in experts_oof if expert_blocks.get(name) != "all"
    ]
    if not source_expert_names:
        source_expert_names = list(experts_oof.keys())
    eq_source = np.mean([pct_by_name[n] for n in source_expert_names], axis=0)
    pq_eq = compute_per_query_metrics(pool, val_targets, val_requests, eq_source)
    eq_metrics = {
        "summary": summarize_metrics(pq_eq),
        "expert_names": source_expert_names,
        "comparison_vs_baseline": compare_with_baseline(
            pq_eq, baseline, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed
        ),
    }
    eq_all = np.mean([pct_by_name[n] for n in experts_oof], axis=0)
    pq_eq_all = compute_per_query_metrics(pool, val_targets, val_requests, eq_all)
    eq_all_metrics = {
        "summary": summarize_metrics(pq_eq_all),
        "expert_names": list(experts_oof.keys()),
        "comparison_vs_baseline": compare_with_baseline(
            pq_eq_all, baseline, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed
        ),
    }
    print(
        f"[h025] equal blend sources: NDCG={eq_metrics['summary']['ndcg_at_10_mean_positive']:.6f}; "
        f"all experts: {eq_all_metrics['summary']['ndcg_at_10_mean_positive']:.6f}",
        flush=True,
    )

    meta_oof: dict[str, np.ndarray] = {}
    meta_metrics: dict[str, dict] = {}
    meta_specs = [
        ("meta_lambdarank", "lambdarank", 150, 0.03, 31),
        ("meta_binary", "binary", 150, 0.03, 31),
    ]
    if args.smoke:
        meta_specs = [(n, o, 5, 0.1, 15) for n, o, *_ in meta_specs]
    y_meta = np.asarray(y, dtype=np.int32)
    for name, objective, rounds, lr, leaves in meta_specs:
        ts = time.time()
        oof = _train_expert(
            X_meta,
            y_meta,
            fold_samples,
            objective,
            dict(rounds=rounds, lr=lr, leaves=leaves),
            n_jobs=n_jobs,
            seed=seed + 100,
            n_folds=n_folds,
        )
        meta_oof[name] = oof
        pq_metrics = compute_per_query_metrics(pool, val_targets, val_requests, oof)
        meta_metrics[name] = {
            "summary": summarize_metrics(pq_metrics),
            "comparison_vs_baseline": compare_with_baseline(
                pq_metrics, baseline, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed
            ),
            "elapsed_s": float(time.time() - ts),
        }
        print(
            f"[h025] {name}: NDCG={meta_metrics[name]['summary']['ndcg_at_10_mean_positive']:.6f}, "
            f"Recall@100={meta_metrics[name]['summary']['recall_at_100_mean_positive']:.6f} "
            f"({time.time() - ts:.1f}s)",
            flush=True,
        )

    # diversity: корреляция percentile-рангов и top-10 hit overlap
    names = list(experts_oof.keys())
    rank_arrays = {n: within_query_percentile(pool, experts_oof[n]) for n in names}
    corr = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            r = float(np.corrcoef(rank_arrays[a], rank_arrays[b])[0, 1])
            corr[f"{a}__{b}"] = r
    hit_sets = {n: top10_hit_set(pool, experts_oof[n]) for n in names}
    overlaps = {}
    nq = pool.nq
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            inter = len(hit_sets[a] & hit_sets[b])
            union = len(hit_sets[a] | hit_sets[b])
            overlaps[f"{a}__{b}"] = {
                "hit10_a": len(hit_sets[a]) / nq,
                "hit10_b": len(hit_sets[b]) / nq,
                "jaccard": inter / max(union, 1),
                "only_a": len(hit_sets[a] - hit_sets[b]),
                "only_b": len(hit_sets[b] - hit_sets[a]),
            }
    oracle_hit = len(set().union(*hit_sets.values())) / nq if hit_sets else 0.0

    results = {
        "experiment_id": "E-20261217-source-experts",
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "cache": str(cache_path),
            "n_folds": n_folds,
            "max_neg": max_neg,
            "seed": seed,
            "n_jobs": n_jobs,
            "smoke": bool(args.smoke),
        },
        "pool_rows": int(pool.nrows),
        "n_queries": int(pool.nq),
        "feature_cols": len(feature_cols),
        "blocks": {k: len(v) for k, v in blocks.items()},
        "block_features": blocks,
        "experts": expert_metrics,
        "equal_blend": eq_metrics,
        "equal_blend_all_experts": eq_all_metrics,
        "meta_models": meta_metrics,
        "meta_feature_cols": meta_feature_cols,
        "diversity": {
            "rank_pearson": corr,
            "top10_hit_overlap": overlaps,
            "oracle_any_expert_hit10": oracle_hit,
        },
        "elapsed_s": float(time.time() - t0),
    }
    np.savez_compressed(
        out_dir / "oof_scores.npz",
        **experts_oof,
        **meta_oof,
        equal_blend=eq_source.astype(np.float32),
        equal_blend_all=eq_all.astype(np.float32),
    )
    best_name = max(
        meta_metrics, key=lambda n: meta_metrics[n]["summary"]["ndcg_at_10_mean_positive"]
    )
    pq_best = compute_per_query_metrics(pool, val_targets, val_requests, meta_oof[best_name])
    save_per_query(pq_best, out_dir / "per_query_best.parquet")
    results["best_meta"] = best_name
    results["best_metrics"] = meta_metrics[best_name]
    (out_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[h025] best={best_name} NDCG={meta_metrics[best_name]['summary']['ndcg_at_10_mean_positive']:.6f}; "
        f"done {time.time() - t0:.1f}s; out={out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
