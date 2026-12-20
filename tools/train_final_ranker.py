#!/usr/bin/env python3
"""Обучить финальные модели H-031/H-036 на OOF-кэше и сохранить их для инференса.

Пример:
    python tools/train_final_ranker.py configs/E-20261218-short-graph-features/config.py \
        --models-dir artifacts/models/h036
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

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402

from avito_i2i.core.config import load_config  # noqa: E402
from avito_i2i.core.paths import work_dir  # noqa: E402


def _resolve_cache(ranker_cfg: dict) -> Path:
    p = Path(str(ranker_cfg["dataset_cache"])).expanduser()
    return p if p.is_absolute() else work_dir() / p


def _resolve_work(value: str | Path) -> Path:
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else ROOT / p


def _sample_indices(
    q_all: np.ndarray,
    y_all: np.ndarray,
    max_neg: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Выбрать запросы с позитивом и случайно проредить негативы до max_neg."""
    pos_q = np.unique(q_all[y_all == 1])
    if pos_q.size == 0:
        raise RuntimeError("В кэше нет положительных строк")
    keep_q = np.isin(q_all, pos_q)
    idx = np.flatnonzero(keep_q)
    neg_mean = float((y_all[idx] == 0).sum()) / max(float(len(pos_q)), 1.0)
    neg_prob = min(1.0, max_neg / max(neg_mean, 1.0))
    rng = np.random.default_rng(seed)
    rnd = rng.random(len(idx))
    keep = (y_all[idx] == 1) | (rnd < neg_prob)
    idx = idx[keep]
    order = np.argsort(q_all[idx], kind="stable")
    idx = idx[order]
    y = y_all[idx]
    q = q_all[idx]
    _, group_sizes = np.unique(q, return_counts=True)
    return idx, y.astype(np.int32), group_sizes.astype(np.int32)


def _sample_frame(
    df, feature_cols: list[str], max_neg: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Polars-вариант сэмплирования train-строк."""
    y_all = df["rel"].to_numpy().astype(np.int32)
    q_all = df["qidx"].to_numpy().astype(np.int64)
    idx, y, group_sizes = _sample_indices(q_all, y_all, max_neg, seed)
    X = df.select(feature_cols).gather(idx).to_numpy().astype(np.float32)
    return X, y, group_sizes


def _arrow_sample_plan(
    path: Path, max_neg: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Прочитать только qidx/rel и посчитать план сэмплирования."""
    import pyarrow.parquet as pq

    keys = pq.read_table(path, columns=["qidx", "rel"])
    q_all = keys["qidx"].to_numpy(zero_copy_only=False).astype(np.int64)
    y_all = keys["rel"].to_numpy(zero_copy_only=False).astype(np.int32)
    del keys
    return _sample_indices(q_all, y_all, max_neg, seed)


def _arrow_fill_features(
    path: Path,
    feature_cols: list[str],
    idx: np.ndarray,
    X: np.ndarray,
    out_offset: int,
    *,
    batch_size: int = 200_000,
) -> None:
    """Потоково прочитать признаки и заполнить строки X[out_offset:...]."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    n_sel = len(idx)
    if n_sel == 0:
        return
    order_pos = np.argsort(idx)
    sorted_rows = idx[order_pos]
    pf = pq.ParquetFile(path)
    offset = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=feature_cols):
        n_rows = batch.num_rows
        lo = int(np.searchsorted(sorted_rows, offset, side="left"))
        hi = int(np.searchsorted(sorted_rows, offset + n_rows, side="left"))
        if hi > lo:
            rel_rows = pa.array(sorted_rows[lo:hi] - offset, type=pa.int64())
            sub = batch.take(rel_rows)
            block = np.empty(
                (hi - lo, len(feature_cols)), dtype=np.float32
            )
            for j, name in enumerate(feature_cols):
                vals = sub.column(name).to_numpy(zero_copy_only=False)
                block[:, j] = vals.astype(np.float32, copy=False)
            X[out_offset + order_pos[lo:hi]] = block
        offset += n_rows
    if offset == 0:
        raise RuntimeError(f"Пустой parquet-файл: {path}")


def _prepare_cache(
    cache_path: Path, derived: str | None, ref_feature_cols: list[str]
):
    import polars as pl
    from evaluate_ranker import _add_derived_features

    meta_path = cache_path.with_suffix(cache_path.suffix + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_cols = list(meta["feature_cols"])
    df = pl.read_parquet(cache_path)
    if derived and list(feature_cols) != list(ref_feature_cols):
        df, derived_cols = _add_derived_features(df, feature_cols, str(derived))
        feature_cols = feature_cols + derived_cols
    if list(feature_cols) != list(ref_feature_cols):
        raise SystemExit(
            f"feature_cols кэша {cache_path} не совпадает с базовым "
            f"({len(feature_cols)} vs {len(ref_feature_cols)})"
        )
    return df, feature_cols


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--models-dir", required=True)
    parser.add_argument(
        "--multicutoff",
        action="store_true",
        help="добавить train-кэши из config.multicutoff.train_caches",
    )
    parser.add_argument(
        "--base-cache",
        default=None,
        help="переопределить базовый train-кэш (например, уже готовый full161 parquet)",
    )
    parser.add_argument(
        "--no-derived",
        action="store_true",
        help="не вычислять derived-признаки: кэши уже содержат финальный набор",
    )
    parser.add_argument(
        "--extra-cache",
        action="append",
        default=[],
        help="доп. train-кэш в формате CUTOFF_HOURS=PATH (можно несколько раз)",
    )
    args = parser.parse_args(argv)

    t0 = time.time()
    cfg = load_config(args.config)
    ranker_cfg = cfg["ranker"]
    exp_id = str(cfg.get("experiment", {}).get("id", ""))
    base_cutoff = int(
        round(float(cfg.get("candidates", {}).get("cutoff_hours", -96)))
    )
    cache_path = (
        _resolve_work(args.base_cache) if args.base_cache else _resolve_cache(ranker_cfg)
    )
    meta_path = cache_path.with_suffix(cache_path.suffix + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    derived = ranker_cfg.get("derived_features")

    arrow_plans: list[
        tuple[Path, int, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    if args.no_derived:
        import pyarrow.parquet as pq

        feature_cols = list(meta["feature_cols"])
        keys = pq.read_table(cache_path, columns=["qidx", "rel"])
        n_rows = keys.num_rows
        n_queries = len(
            np.unique(keys["qidx"].to_numpy(zero_copy_only=False))
        )
        del keys
        print(
            f"[train-final] pool={n_rows} queries={n_queries} "
            f"features={len(feature_cols)} (no-derived) ({time.time() - t0:.1f}s)",
            flush=True,
        )
        seed = int(ranker_cfg.get("seed", 42))
        max_neg = int(ranker_cfg.get("max_negatives_per_request", 50))
        idx_b, y_b, gs_b = _arrow_sample_plan(cache_path, max_neg, seed)
        arrow_plans.append((cache_path, base_cutoff, idx_b, y_b, gs_b))
        X_base = y_base = gs_base = None
    else:
        import polars as pl
        from evaluate_ranker import _add_derived_features

        feature_cols = list(meta["feature_cols"])
        pool = pl.read_parquet(cache_path)
        if derived:
            pool, derived_cols = _add_derived_features(pool, feature_cols, str(derived))
            feature_cols = feature_cols + derived_cols
        print(
            f"[train-final] pool={pool.height} queries={pool['qidx'].n_unique()} "
            f"features={len(feature_cols)} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        seed = int(ranker_cfg.get("seed", 42))
        max_neg = int(ranker_cfg.get("max_negatives_per_request", 50))
        X_base, y_base, gs_base = _sample_frame(pool, feature_cols, max_neg, seed)
        del pool

    X_parts: list[np.ndarray] = [X_base] if X_base is not None else []
    y_parts: list[np.ndarray] = [y_base] if y_base is not None else []
    gs_parts: list[np.ndarray] = [gs_base] if gs_base is not None else []

    mc_cutoffs: list[int] = []

    def add_extra_cache(h: int, extra_path: Path, j: int) -> None:
        if args.no_derived:
            extra_meta_path = extra_path.with_suffix(extra_path.suffix + ".meta.json")
            extra_meta = json.loads(extra_meta_path.read_text(encoding="utf-8"))
            if list(extra_meta["feature_cols"]) != list(feature_cols):
                raise SystemExit(
                    f"feature_cols кэша {extra_path} не совпадает с базовым"
                )
            idx_e, y_e, gs_e = _arrow_sample_plan(
                extra_path, max_neg, seed + 1000 + j
            )
            arrow_plans.append((extra_path, h, idx_e, y_e, gs_e))
        else:
            extra_df, _ = _prepare_cache(extra_path, derived, feature_cols)
            X_e, y_e, gs_e = _sample_frame(
                extra_df, feature_cols, max_neg, seed + 1000 + j
            )
            del extra_df
            X_parts.append(X_e)
            y_parts.append(y_e)
            gs_parts.append(gs_e)
        print(
            f"[train-final] extra cutoff {h}: rows={len(y_e)} groups={len(gs_e)} "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )
        mc_cutoffs.append(h)

    if args.multicutoff:
        mc = cfg.get("multicutoff")
        if not mc:
            raise SystemExit("--multicutoff: в конфиге нет секции multicutoff")
        train_caches = mc["train_caches"]
        cutoffs_raw = mc.get("train_cutoffs") or sorted(train_caches.keys())
        for j, h_raw in enumerate(cutoffs_raw):
            h = int(h_raw)
            spec = train_caches[h] if h in train_caches else train_caches[str(h)]
            add_extra_cache(h, _resolve_work(spec["cache"]), j)
    for raw in args.extra_cache:
        if "=" not in str(raw):
            raise SystemExit(f"--extra-cache ожидает CUTOFF=PATH, получено {raw!r}")
        h_s, path_s = str(raw).split("=", 1)
        add_extra_cache(int(h_s), _resolve_work(path_s), len(mc_cutoffs))

    if args.no_derived:
        total_rows = sum(len(plan[3]) for plan in arrow_plans)
        X = np.empty((total_rows, len(feature_cols)), dtype=np.float32)
        y_parts = []
        gs_parts = []
        offset = 0
        for path, h, idx_p, y_p, gs_p in arrow_plans:
            _arrow_fill_features(path, feature_cols, idx_p, X, offset)
            offset += len(y_p)
            y_parts.append(y_p)
            gs_parts.append(gs_p)
            print(
                f"[train-final] filled cutoff {h}: rows={len(y_p)} "
                f"total={offset}/{total_rows} ({time.time() - t0:.1f}s)",
                flush=True,
            )
        del arrow_plans
    else:
        X = np.ascontiguousarray(np.concatenate(X_parts, axis=0), dtype=np.float32)
        del X_parts
    y = np.concatenate(y_parts, axis=0).astype(np.int32)
    group_sizes = np.concatenate(gs_parts, axis=0).astype(np.int32)
    del y_parts, gs_parts
    q = np.repeat(np.arange(len(group_sizes), dtype=np.int64), group_sizes)
    print(
        f"[train-final] rows={len(y)} groups={len(group_sizes)} "
        f"cutoffs={mc_cutoffs or [base_cutoff]} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    out_dir = Path(args.models_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = []
    kind = str(ranker_cfg.get("kind"))
    if kind == "lightgbm_lambdarank":
        specs = [dict(ranker_cfg, name=ranker_cfg.get("name", "lightgbm_lambdarank"))]
    else:
        specs = list(ranker_cfg.get("models", []))
    weights = ranker_cfg.get("blend", {}).get("weights")
    if not weights or len(weights) != len(specs):
        weights = [1.0] * len(specs)

    names = []
    for i, spec in enumerate(specs):
        name = str(spec.get("name", spec.get("objective", f"model{i}")))
        names.append(name)
        lib = str(spec.get("library", "lightgbm")).lower()
        objective = str(spec.get("objective", "lambdarank"))
        rounds = int(spec.get("num_boost_round", 250))
        if lib == "catboost":
            from catboost import CatBoostClassifier, CatBoostRanker

            loss_map = {
                "yetirank": "YetiRank",
                "yetirankpairwise": "YetiRankPairwise",
                "querysoftmax": "QuerySoftMax",
                "pairlogit": "PairLogit",
            }
            cat_loss = "Logloss" if objective == "binary" else loss_map[objective]
            common = dict(
                iterations=rounds,
                learning_rate=float(spec.get("learning_rate", 0.05)),
                depth=int(spec.get("depth", 6)),
                l2_leaf_reg=float(spec.get("l2_leaf_reg", 5.0)),
                random_seed=int(spec.get("seed", 44)),
                thread_count=int(ranker_cfg.get("n_jobs", 16)),
                allow_writing_files=False,
                verbose=False,
                bootstrap_type="Bernoulli",
                subsample=float(spec.get("subsample", 0.8)),
                rsm=float(spec.get("rsm", spec.get("colsample_bytree", 0.8))),
                border_count=int(spec.get("border_count", 127)),
            )
            if objective == "binary":
                model = CatBoostClassifier(loss_function=cat_loss, eval_metric="Logloss", **common)
                model.fit(X, y)
            else:
                model = CatBoostRanker(loss_function=cat_loss, **common)
                model.fit(X, y, group_id=q)
            model.save_model(str(out_dir / f"{name}.cbm"))
        else:
            params = {
                "objective": "lambdarank" if objective == "lambdarank" else objective,
                "metric": "ndcg" if objective == "lambdarank" else "binary_logloss",
                "ndcg_eval_at": [10],
                "label_gain": [0, 1],
                "learning_rate": float(spec.get("learning_rate", 0.04)),
                "num_leaves": int(spec.get("num_leaves", 63)),
                "min_child_samples": int(spec.get("min_child_samples", 50)),
                "subsample": float(spec.get("subsample", 0.8)),
                "subsample_freq": 1,
                "colsample_bytree": float(spec.get("colsample_bytree", 0.8)),
                "n_jobs": int(ranker_cfg.get("n_jobs", 16)),
                "verbosity": -1,
                "seed": int(spec.get("seed", 42)),
            }
            if objective == "lambdarank":
                dtrain = lgb.Dataset(X, label=y, group=group_sizes, free_raw_data=True)
            else:
                dtrain = lgb.Dataset(X, label=y, free_raw_data=True)
            model = lgb.train(params, dtrain, num_boost_round=rounds)
            model.save_model(str(out_dir / f"{name}.txt"))
        print(f"[train-final] saved {name} ({time.time() - t0:.1f}s)", flush=True)

    manifest = {
        "experiment_id": exp_id,
        "feature_cols": feature_cols,
        "model_names": names,
        "model_libraries": [str(s.get("library", "lightgbm")).lower() for s in specs],
        "model_objectives": [str(s.get("objective", "lambdarank")) for s in specs],
        "blend_weights": [float(w) for w in weights],
        "derived_features": str(derived) if derived else None,
        "trained_rows": int(len(y)),
        "groups": int(len(group_sizes)),
        "multicutoff_cutoffs": mc_cutoffs,
        "seed": seed,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[train-final] done in {time.time() - t0:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
