#!/usr/bin/env python3
"""Предрасчёт направленных time-aware co-visitation признаков для пула запросов.

Пример:
    uv run python tools/build_time_graph_features.py --config configs/E-20261217-time-graph/config.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src",):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import polars as pl  # noqa: E402

from avito_i2i.core.config import load_config  # noqa: E402
from avito_i2i.core.paths import data_file, work_dir  # noqa: E402
from avito_i2i.data.loaders import load_catalog  # noqa: E402
from avito_i2i.snapshots import build_time_aware_pair_features  # noqa: E402
from avito_i2i.validation import build_historical_split  # noqa: E402
from avito_i2i.validation.splits import US_PER_HOUR  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    t0 = time.time()
    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    val_cfg = cfg.get("validation", {})
    seq_cfg = cfg["ranker"]["extra_seq_graph"]
    cutoff_hours = float(cfg["candidates"].get("cutoff_hours", -96))
    cutoff_us = int(cutoff_hours * US_PER_HOUR)
    catalog = load_catalog(data_file(data_cfg["catalog_filename"]))
    history_path = data_file(data_cfg["history_filename"])
    split = build_historical_split(
        history_path,
        catalog,
        cutoff_us,
        request_window_hours=float(val_cfg.get("request_window_hours", 6)),
        target_horizon_hours=float(val_cfg.get("target_horizon_hours", 24)),
        target_event_type=val_cfg.get("target_event_type", "first_text_message"),
    )
    positive_requests = split.positive_requests()
    snapshot_cutoff_us = cutoff_us - int(float(seq_cfg.get("snapshot_lag_hours", 6)) * US_PER_HOUR)
    anchors = positive_requests["anchor_item_id"].unique().to_list()
    print(
        f"[time_graph] requests={positive_requests.height}, anchors={len(anchors)}, "
        f"snapshot={snapshot_cutoff_us / US_PER_HOUR:+.1f}h",
        flush=True,
    )
    features = build_time_aware_pair_features(
        history_path,
        catalog,
        anchors,
        snapshot_cutoff_us,
        window_hours=float(seq_cfg.get("window_hours", 168.0)),
        max_items_per_user_group=int(seq_cfg.get("max_items_per_user_group", 10)),
        event_weights=seq_cfg.get("event_weights"),
    )
    cache_path = Path(str(seq_cfg.get("cache", "cache/seq_graph_T96.parquet"))).expanduser()
    if not cache_path.is_absolute():
        cache_path = work_dir() / cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    features.write_parquet(cache_path, compression="zstd")
    print(
        f"[time_graph] rows={features.height}, cols={features.width}, "
        f"saved={cache_path} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
