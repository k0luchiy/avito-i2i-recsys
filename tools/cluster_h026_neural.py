#!/usr/bin/env python3
"""H-026: neural listwise ranker (MLP + ListNet) на кэше H-012 (кластер, numpy+pyarrow)."""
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
    Pool,
    compare_per_query,
    compare_with_baseline,
    compute_per_query_metrics,
    compute_user_folds,
    load_pool,
    save_per_query,
    summarize_metrics,
    top10_hit_set,
    within_query_percentile,
)


def _build_padded_groups(pool: Pool) -> dict:
    qidx = pool.qidx
    nq = pool.nq
    order_q = pool.order_q
    starts, ends = pool.starts, pool.ends
    sizes = ends - starts
    width = int(sizes.max())
    if width <= 0:
        raise RuntimeError("Пустой пул")
    # copy признаков в порядке запросов и signed-log преобразование (без меток).
    # Важно: sign не перезаписывает исходную матрицу до умножения.
    X_raw = np.ascontiguousarray(pool.X[order_q], dtype=np.float32)
    X_sorted = np.sign(X_raw)
    X_sorted *= np.log1p(np.abs(X_raw))
    del X_raw
    y_sorted = pool.rel[order_q].astype(np.float32)

    X_pad = np.zeros((nq, width, X_sorted.shape[1]), dtype=np.float32)
    y_pad = np.zeros((nq, width), dtype=np.float32)
    mask = np.zeros((nq, width), dtype=bool)
    orig_rows = np.full((nq, width), -1, dtype=np.int32)
    for qi in range(nq):
        s, e = int(starts[qi]), int(ends[qi])
        n = e - s
        if n <= 0:
            continue
        X_pad[qi, :n] = X_sorted[s:e]
        if n < width:
            X_pad[qi, n:] = X_sorted[e - 1]
        y_pad[qi, :n] = y_sorted[s:e]
        mask[qi, :n] = True
        orig_rows[qi, :n] = order_q[s:e]
    del X_sorted, y_sorted
    return {
        "nq": nq,
        "width": width,
        "X_pad": X_pad,
        "y_pad": y_pad,
        "mask": mask,
        "orig_rows": orig_rows,
        "starts": starts,
        "ends": ends,
        "nrows": pool.nrows,
        "qidx": qidx,
    }


def _train_neural_oof(
    data: dict,
    feature_dim: int,
    fold_arr: np.ndarray,
    run_cfg: dict,
    args,
) -> tuple[np.ndarray, dict]:
    import torch
    import torch.nn as nn

    device_name = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(int(args.n_jobs or run_cfg.get("n_jobs", 12)))
    else:
        torch.set_num_threads(1)
    print(f"[h026] torch={torch.__version__} device={device}", flush=True)

    epochs = int(args.epochs or (2 if args.smoke else run_cfg.get("epochs", 12)))
    hidden = [int(x) for x in (args.hidden.split(",") if args.hidden else run_cfg.get("hidden", [128, 64, 32]))]
    dropout = float(args.dropout if args.dropout is not None else run_cfg.get("dropout", 0.15))
    batch_groups = int(args.batch_groups or (64 if args.smoke else run_cfg.get("batch_groups", 256)))
    lr = float(args.lr or run_cfg.get("lr", 1e-3))
    wd = float(run_cfg.get("weight_decay", 1e-4))
    n_folds = int(run_cfg.get("n_folds", 5))
    seed = int(run_cfg.get("seed", 42))

    class Net(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            layers: list[nn.Module] = []
            prev = d
            for h in hidden:
                layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(dropout)]
                prev = h
            layers.append(nn.Linear(prev, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x).squeeze(-1)

    order_q = np.argsort(data["qidx"], kind="stable")
    fold_sorted = fold_arr[order_q]
    qfold = fold_sorted[data["starts"]]

    X_t = torch.from_numpy(data["X_pad"]).to(device)
    y_t = torch.from_numpy(data["y_pad"]).to(device)
    mask_t = torch.from_numpy(data["mask"]).to(device)
    oof = np.zeros(data["nrows"], dtype=np.float32)
    y_sum = data["y_pad"].sum(axis=1)
    fold_times = {}
    for fold in range(n_folds):
        tf = time.time()
        train_q = np.flatnonzero((qfold != fold) & (y_sum > 0))
        val_q = np.flatnonzero(qfold == fold)
        if len(train_q) == 0:
            continue
        # Нормализация signed-log признаков считается только по train-фолду
        # (только по реальным кандидатам, без padding) — никакой утечки val.
        sum_x = np.zeros(feature_dim, dtype=np.float64)
        sum_x2 = np.zeros(feature_dim, dtype=np.float64)
        count_rows = 0
        for s0 in range(0, len(train_q), 1024):
            qb = train_q[s0 : s0 + 1024]
            xb = data["X_pad"][qb]
            mb = data["mask"][qb]
            vals = xb[mb]
            if vals.size == 0:
                continue
            vals64 = vals.astype(np.float64)
            sum_x += vals64.sum(axis=0)
            sum_x2 += (vals64 * vals64).sum(axis=0)
            count_rows += int(vals.shape[0])
        if count_rows == 0:
            mean_np = np.zeros(feature_dim, dtype=np.float32)
            std_np = np.ones(feature_dim, dtype=np.float32)
        else:
            mean_np = (sum_x / count_rows).astype(np.float32)
            var_np = np.maximum(sum_x2 / count_rows - mean_np.astype(np.float64) ** 2, 1e-12)
            std_np = np.sqrt(var_np).astype(np.float32)
            std_np[std_np < 1e-6] = 1.0
        mean_t = torch.from_numpy(mean_np).to(device)
        std_t = torch.from_numpy(std_np).to(device)
        torch.manual_seed(seed + fold)
        np.random.seed(seed + fold)
        model = Net(feature_dim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        rng = np.random.default_rng(seed + fold)
        for epoch in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(train_q)
            total_loss = 0.0
            n_batches = 0
            for bs in range(0, len(perm), batch_groups):
                qb = perm[bs : bs + batch_groups]
                idx = torch.as_tensor(qb, dtype=torch.long, device=device)
                xb = ((X_t[idx] - mean_t) / std_t).clamp(-6.0, 6.0)
                logits = model(xb).masked_fill(~mask_t[idx], -1e9)
                yb = y_t[idx]
                target = yb / yb.sum(dim=1, keepdim=True).clamp_min(1e-9)
                logp = torch.log_softmax(logits, dim=1)
                loss = -(target * logp).sum(dim=1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                total_loss += float(loss.detach())
                n_batches += 1
            sched.step()
            print(
                f"[h026] fold {fold} epoch {epoch:02d}/{epochs} "
                f"loss={total_loss / max(n_batches, 1):.4f} ({time.time() - tf:.1f}s)",
                flush=True,
            )
        model.eval()
        scores_val = np.empty((len(val_q), data["width"]), dtype=np.float32)
        with torch.no_grad():
            for bs in range(0, len(val_q), 512):
                qb = val_q[bs : bs + 512]
                idx = torch.as_tensor(qb, dtype=torch.long, device=device)
                xb = ((X_t[idx] - mean_t) / std_t).clamp(-6.0, 6.0)
                logits = model(xb).cpu().numpy()
                scores_val[bs : bs + len(qb)] = logits
        starts, ends, orig_rows = data["starts"], data["ends"], data["orig_rows"]
        for local_i, qi in enumerate(val_q):
            n = int(ends[qi] - starts[qi])
            orig = orig_rows[qi, :n].astype(np.int64)
            oof[orig] = scores_val[local_i, :n]
        fold_times[str(fold)] = float(time.time() - tf)
        print(f"[h026] fold {fold} done ({time.time() - tf:.1f}s)", flush=True)
    return oof, {
        "device": device_name,
        "epochs": epochs,
        "hidden": hidden,
        "dropout": dropout,
        "batch_groups": batch_groups,
        "lr": lr,
        "weight_decay": wd,
        "n_folds": n_folds,
        "fold_times_s": fold_times,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--meta", default=None)
    parser.add_argument("--val-requests", default=None)
    parser.add_argument("--val-targets", default=None)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--h025-oof", default=None)
    parser.add_argument("--h025-results", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--blend-only", action="store_true")
    parser.add_argument("--limit-queries", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--hidden", default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--batch-groups", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    t0 = time.time()
    cfg = load_config(args.config) if args.config else {}
    paths_cfg = cfg.get("paths", {})
    run_cfg = dict(cfg.get("run", {}))
    if args.smoke:
        run_cfg["n_folds"] = 2

    def resolve(value: str | None, key: str, default: str) -> Path:
        p = Path(value or paths_cfg.get(key, default))
        return p if p.is_absolute() else ROOT / p

    cache_path = resolve(args.cache, "cache", "artifacts/cluster_cache/pool_v3.parquet")
    meta_path = resolve(args.meta, "meta", str(cache_path) + ".meta.json")
    val_requests = resolve(args.val_requests, "val_requests", "artifacts/cluster_upload/val_requests.parquet")
    val_targets = resolve(args.val_targets, "val_targets", "artifacts/cluster_upload/val_targets.parquet")
    baseline = resolve(args.baseline, "baseline_per_query", "artifacts/cluster_cache/per_query.parquet")
    out_dir = resolve(args.out_dir, "output_dir", "artifacts/cluster_runs/E-20261217-neural-listwise")
    h025_oof = resolve(args.h025_oof, "h025_oof", "artifacts/cluster_runs/E-20261217-source-experts/oof_scores.npz")
    h025_results = resolve(
        args.h025_results, "h025_results", "artifacts/cluster_runs/E-20261217-source-experts/results.json"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    n_folds = int(run_cfg.get("n_folds", 5))
    seed = int(run_cfg.get("seed", 42))
    bootstrap_samples = int(run_cfg.get("bootstrap_samples", 2000))
    bootstrap_seed = int(run_cfg.get("bootstrap_seed", 42))

    print(f"[h026] cache={cache_path} folds={n_folds} smoke={args.smoke} limit={args.limit_queries}", flush=True)
    pool = load_pool(cache_path, meta_path=meta_path)
    feature_cols = list(pool.feature_cols)
    if args.limit_queries > 0:
        pool = pool.subset_rows(pool.qidx < args.limit_queries)
    fold_arr = compute_user_folds(pool.user_id, val_requests, n_folds=n_folds, seed=seed)
    print(
        f"[h026] pool={pool.nrows} rows, queries={pool.nq}, features={len(feature_cols)} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )

    data = None
    if args.blend_only:
        oof_path = out_dir / "oof_neural.npy"
        if not oof_path.exists():
            raise SystemExit(f"--blend-only: не найден {oof_path}")
        oof = np.load(oof_path)
        prev_results_path = out_dir / "results.json"
        if prev_results_path.exists():
            prev = json.loads(prev_results_path.read_text(encoding="utf-8"))
            train_info = dict(prev.get("config", {}))
            train_info["blend_only"] = True
        else:
            train_info = {"blend_only": True}
        print(f"[h026] blend-only: загружен {oof_path} ({time.time() - t0:.1f}s)", flush=True)
    else:
        data = _build_padded_groups(pool)
        print(
            f"[h026] groups={data['nq']}, width={data['width']}, "
            f"X_pad={data['X_pad'].shape} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        oof, train_info = _train_neural_oof(data, len(feature_cols), fold_arr, run_cfg, args)
        np.save(out_dir / "oof_neural.npy", oof)

    pq_neural = compute_per_query_metrics(pool, val_targets, val_requests, oof)
    neural_summary = summarize_metrics(pq_neural)
    neural_comparison = compare_with_baseline(
        pq_neural, baseline, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed
    )
    print(
        f"[h026] neural standalone: NDCG={neural_summary['ndcg_at_10_mean_positive']:.6f}, "
        f"Recall={neural_summary['recall_at_100_mean_positive']:.6f}, "
        f"hit@10={neural_summary['hit_at_10_positive']:.6f}",
        flush=True,
    )

    blend_info = None
    if h025_oof.exists() and h025_results.exists():
        hres = json.loads(h025_results.read_text(encoding="utf-8"))
        best_meta = hres.get("best_meta", "meta_lambdarank")
        z = np.load(h025_oof, allow_pickle=True)
        if best_meta in z.files:
            base_scores = z[best_meta].astype(np.float64)
            if len(base_scores) != pool.nrows:
                print(
                    f"[h026] WARN: длина H-025 OOF ({len(base_scores)}) != pool ({pool.nrows}) — бленд пропущен",
                    flush=True,
                )
            else:
                pct_n = within_query_percentile(pool, oof)
                pct_b = within_query_percentile(pool, base_scores)
                blend = 0.5 * pct_n + 0.5 * pct_b
                pq_blend = compute_per_query_metrics(pool, val_targets, val_requests, blend)
                pq_base = compute_per_query_metrics(pool, val_targets, val_requests, base_scores)
                summary_blend = summarize_metrics(pq_blend)
                comp_blend_baseline = compare_with_baseline(
                    pq_blend, baseline, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed
                )
                comp_vs_h025 = compare_per_query(
                    pq_blend, pq_base, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed
                )
                pct_corr = float(np.corrcoef(pct_n, pct_b)[0, 1])
                hits_n = top10_hit_set(pool, oof)
                hits_b = top10_hit_set(pool, base_scores)
                nq = pool.nq
                diversity = {
                    "within_query_pearson_pct": pct_corr,
                    "hit10_neural": len(hits_n) / nq,
                    "hit10_h025": len(hits_b) / nq,
                    "jaccard_top10": len(hits_n & hits_b) / max(len(hits_n | hits_b), 1),
                    "only_neural": len(hits_n - hits_b),
                    "only_h025": len(hits_b - hits_n),
                    "oracle_union_hit10": len(hits_n | hits_b) / nq,
                }
                blend_info = {
                    "h025_best_meta": best_meta,
                    "summary": summary_blend,
                    "comparison_vs_h019": comp_blend_baseline,
                    "comparison_vs_h025": comp_vs_h025,
                    "diversity": diversity,
                }
                save_per_query(pq_blend, out_dir / "per_query_blend.parquet")
                np.save(out_dir / "blend_scores.npy", blend.astype(np.float32))
                print(
                    f"[h026] blend with H-025({best_meta}): NDCG={summary_blend['ndcg_at_10_mean_positive']:.6f}, "
                    f"corr={pct_corr:.3f}, jaccard={diversity['jaccard_top10']:.3f}",
                    flush=True,
                )
        else:
            print(f"[h026] WARN: ключ {best_meta} не найден в {h025_oof}", flush=True)
    else:
        print(f"[h026] WARN: H-025 OOF не найден ({h025_oof}) — бленд пропущен", flush=True)

    results = {
        "experiment_id": "E-20261217-neural-listwise",
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "cache": str(cache_path),
            "n_folds": n_folds,
            "seed": seed,
            "smoke": bool(args.smoke),
            "limit_queries": int(args.limit_queries),
            **train_info,
        },
        "pool_rows": int(pool.nrows),
        "n_queries": int(pool.nq),
        "neural": {
            "summary": neural_summary,
            "comparison_vs_h019": neural_comparison,
        },
        "blend_with_h025": blend_info,
        "elapsed_s": float(time.time() - t0),
    }
    (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    save_per_query(pq_neural, out_dir / "per_query_neural.parquet")
    print(f"[h026] done {time.time() - t0:.1f}s; out={out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
