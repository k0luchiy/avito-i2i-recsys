#!/usr/bin/env python3
"""Экспортировать full-кэш признаков (base + derived_features) для cluster-скриптов.

`evaluate_ranker.py --cache-only` пишет базовый кэш (без derived-колонок);
`cluster_multicutoff_oof.py` / `cluster_gbdt_ensemble.py` ожидают полный
parquet с уже добавленными derived-признаками (как `h047_full161.parquet`).

Пример:
  uv run python tools/export_full_cache.py \
    --config configs/E-20261220-independent-extra-sources/config.py \
    --out artifacts/cluster_upload/h051_val_full171.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import polars as pl  # noqa: E402

from avito_i2i.core.config import load_config  # noqa: E402
from avito_i2i.core.paths import work_dir  # noqa: E402
from evaluate_ranker import _add_derived_features  # noqa: E402


def _resolve(value: str | Path) -> Path:
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else ROOT / p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache", default=None, help="base parquet; по умолчанию ranker.dataset_cache")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    ranker_cfg = cfg["ranker"]
    if args.cache:
        cache_path = _resolve(args.cache)
    else:
        raw = Path(str(ranker_cfg["dataset_cache"])).expanduser()
        cache_path = raw if raw.is_absolute() else work_dir() / raw
    meta_path = cache_path.with_suffix(cache_path.suffix + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_cols = list(meta["feature_cols"])
    df = pl.read_parquet(cache_path)
    derived_version = ranker_cfg.get("derived_features")
    derived_cols: list[str] = []
    if derived_version:
        df, derived_cols = _add_derived_features(df, feature_cols, str(derived_version))
    all_feat = feature_cols + [c for c in derived_cols if c not in feature_cols]
    out_path = _resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.select(["qidx", "user_id", "item_id", "rel"] + all_feat).write_parquet(
        out_path, compression="zstd"
    )
    out_path.with_suffix(out_path.suffix + ".meta.json").write_text(
        json.dumps(
            {
                "feature_cols": all_feat,
                "derived_features": derived_version,
                "cache_signature": meta.get("cache_signature"),
                "source_cache": str(cache_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[export] rows={df.height} features={len(all_feat)} -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
