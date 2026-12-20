#!/usr/bin/env python3
"""H-046: собрать train-кэши H-045-конфигурации на более ранних отсечках.

Для каждого cutoff_hours:
  1. строит positive_requests через build_historical_split;
  2. генерирует short24 RRF (top-100) и archive-msg retrieval (top-100);
  3. объединяет top-50+top-50 в extra_ranking;
  4. запускает evaluate_ranker.py --cache-only с этим cutoff/extra_ranking;
  5. экспортирует полный 161-признаковый parquet для кластерного обучения.

Пример:
  PYTHONPATH=src python tools/build_multicutoff_caches.py \
      --config configs/E-20261219-multicutoff/config.py --cutoffs -168 -144 -120
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import polars as pl  # noqa: E402

from avito_i2i.core.config import load_config  # noqa: E402
from avito_i2i.core.paths import data_file  # noqa: E402
from avito_i2i.data.loaders import load_catalog  # noqa: E402
from avito_i2i.validation import build_historical_split  # noqa: E402
from avito_i2i.validation.splits import US_PER_HOUR  # noqa: E402
from evaluate_ranker import _add_derived_features  # noqa: E402


def _run(cmd: list[str], *, cwd: Path = ROOT) -> None:
    print("[multicutoff] $", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cutoffs", nargs="+", type=int, default=[-168, -144, -120])
    parser.add_argument("--requests-config", default=None)
    parser.add_argument("--reuse-sources", action="store_true")
    parser.add_argument("--top-secondary", type=int, default=50)
    parser.add_argument("--combined-prefix", default="archive50_short50")
    parser.add_argument(
        "--separate-extra-sources",
        action="store_true",
        help="не склеивать short24 и archive_msg, а передать два независимых extra_rankings",
    )
    parser.add_argument("--archive-top-k", type=int, default=150)
    parser.add_argument("--anchor-seed-weight", type=float, default=None)
    parser.add_argument("--cache-prefix", default="multicutoff")
    parser.add_argument("--out-prefix", default="h046_train")
    parser.add_argument(
        "--reference-meta",
        default="artifacts/cluster_upload/h045_full161.parquet.meta.json",
    )
    args = parser.parse_args(argv)

    cfg_path = Path(args.config).resolve()
    req_cfg = (
        Path(args.requests_config).resolve() if args.requests_config else cfg_path
    )
    cfg = load_config(cfg_path)
    hist_path = data_file(cfg.get("data", {}).get("history_filename", "history.parquet"))
    catalog_path = data_file(cfg.get("data", {}).get("catalog_filename", "catalog.parquet"))
    catalog = load_catalog(catalog_path)
    out_base = ROOT / "artifacts" / "multicutoff"
    out_base.mkdir(parents=True, exist_ok=True)
    upload_dir = ROOT / "artifacts" / "cluster_upload"
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Ориентир: порядок 161 признаков эталонного кэша, чтобы кэши точно совпадали по схеме.
    ref_meta_path = ROOT / args.reference_meta
    ref_feature_cols = json.loads(ref_meta_path.read_text())["feature_cols"] if ref_meta_path.exists() else None

    t_all = time.time()
    for h in args.cutoffs:
        cutoff_hours = float(h)
        cutoff_us = int(cutoff_hours * US_PER_HOUR)
        tag = f"m{abs(int(h))}"
        t0 = time.time()
        print(f"\n=== cutoff {cutoff_hours:+.0f}h ({tag}) ===", flush=True)

        split = build_historical_split(hist_path, catalog, cutoff_us)
        pos = split.positive_requests()
        req_path = out_base / f"requests_{tag}.parquet"
        pos.write_parquet(req_path)
        print(f"[multicutoff] split requests={split.n_requests} positive={split.n_positive_requests} targets={split.n_targets} -> {req_path}", flush=True)

        short_path = out_base / (
            f"short24_rrf_{tag}_top100_v2.npz"
            if args.separate_extra_sources
            else f"short24_rrf_{tag}_top100.npz"
        )
        if args.reuse_sources and short_path.exists():
            print(f"[multicutoff] reuse {short_path}", flush=True)
        else:
            _run(
                [
                    sys.executable, "tools/build_short_source_ranking.py",
                    "--requests", str(req_path),
                    "--cutoff-hours", str(cutoff_hours),
                    "--window-hours", "24",
                    "--top-k", "100",
                    "--exp-weight", "1.0",
                    "--i2i-weight", "0.5",
                    "--out", str(short_path),
                ]
            )
        archive_top_k = int(args.archive_top_k) if args.separate_extra_sources else 100
        archive_path = out_base / (
            f"archive_msg_{tag}_top{archive_top_k}.npz"
            if not args.separate_extra_sources
            else f"archive_msg_{tag}_top{archive_top_k}_v2.npz"
        )
        if args.reuse_sources and archive_path.exists():
            print(f"[multicutoff] reuse {archive_path}", flush=True)
        else:
            archive_cmd = [
                sys.executable, "tools/build_archive_msg_ranking.py",
                "--config", str(req_cfg),
                "--requests", str(req_path),
                "--cutoff-hours", str(cutoff_hours),
                "--out", str(archive_path),
            ]
            if args.separate_extra_sources:
                archive_cmd += ["--top-k", str(archive_top_k)]
                if args.anchor_seed_weight is not None:
                    archive_cmd += [
                        "--anchor-seed-weight",
                        str(float(args.anchor_seed_weight)),
                    ]
            _run(archive_cmd)
        cache_rel = f"cache/{args.cache_prefix}_{tag}.parquet"
        cache_abs = ROOT / "artifacts" / cache_rel
        meta_abs = cache_abs.with_suffix(cache_abs.suffix + ".meta.json")
        for p in (cache_abs, meta_abs):
            if p.exists():
                p.unlink()
        if args.separate_extra_sources:
            short_rel = str(short_path.relative_to(ROOT))
            arch_rel = str(archive_path.relative_to(ROOT))
            tmp_cfg = out_base / f"_tmp_cfg_{tag}.py"
            base_rel = os.path.relpath(cfg_path, tmp_cfg.parent)
            tmp_cfg.write_text(
                "\n".join(
                    [
                        f'_base_ = ["{base_rel}"]',
                        "candidates = dict(",
                        f"    cutoff_hours={int(h)},",
                        "    extra_ranking=None,",
                        "    extra_rankings=[",
                        f'        dict(path="{short_rel}", top_k=50, feature_prefix="shortsrc"),',
                        f'        dict(path="{arch_rel}", top_k=100, feature_prefix="arch"),',
                        "    ],",
                        ")",
                        f'ranker = dict(dataset_cache="{cache_rel}")',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            _run(
                [
                    sys.executable, "tools/evaluate_ranker.py", str(tmp_cfg),
                    "--cache-only",
                ]
            )
        else:
            combined_path = out_base / f"{args.combined_prefix}_{tag}_top150.npz"
            _run(
                [
                    sys.executable, "tools/combine_extra_rankings.py",
                    "--primary", str(short_path),
                    "--secondary", str(archive_path),
                    "--top-primary", "50",
                    "--top-secondary", str(args.top_secondary),
                    "--out", str(combined_path),
                ]
            )
            _run(
                [
                    sys.executable, "tools/evaluate_ranker.py", str(cfg_path),
                    "--cache-only",
                    "--set", f"candidates.cutoff_hours={int(h)}",
                    "--set", f"candidates.extra_ranking.path={combined_path.relative_to(ROOT)}",
                    "--set", f"ranker.dataset_cache={cache_rel}",
                ]
            )

        meta = json.loads(meta_abs.read_text())["feature_cols"]
        df = pl.read_parquet(cache_abs)
        derived_version = str(cfg.get("ranker", {}).get("derived_features") or "v3")
        df2, derived = _add_derived_features(df, meta, derived_version)
        all_feat = meta + derived
        if ref_feature_cols is not None and all_feat != ref_feature_cols:
            raise SystemExit(
                f"feature_cols кэша {tag} не совпадает с эталоном: "
                f"{len(all_feat)} vs {len(ref_feature_cols)}"
            )
        full_path = upload_dir / f"{args.out_prefix}_{tag}_full{len(all_feat)}.parquet"
        df2.select(["qidx", "user_id", "item_id", "rel"] + all_feat).write_parquet(
            full_path, compression="zstd"
        )
        full_path.with_suffix(full_path.suffix + ".meta.json").write_text(
            json.dumps(
                {
                    "feature_cols": all_feat,
                    "derived_features": derived_version,
                    "cutoff_hours": h,
                    "cache_signature": json.loads(meta_abs.read_text()).get("cache_signature"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"[multicutoff] {tag} done rows={df2.height} features={len(all_feat)} "
            f"full={full_path} ({time.time() - t0:.1f}s)",
            flush=True,
        )
    print(f"[multicutoff] ALL DONE in {time.time() - t_all:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
