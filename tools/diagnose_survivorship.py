#!/usr/bin/env python3
"""Диагностика survivorship bias исторической валидации.

Для каждой отсечки T0 считает:
  * запросы в окне (T0 - 6ч, T0] и цели first_text_message в (T0, T0+24ч];
  * сколько целей/пар/позитивных запросов теряется из-за inner join с текущим
    catalog.parquet (объявления, снятые до момента сбора t=0);
  * распределение по относительным суткам/часам (абсолютный день недели
    восстановить нельзя: времена в датасете заданы смещением от момента сбора).

Запуск:
  uv run python tools/diagnose_survivorship.py \
      --cutoffs -168,-144,-120,-96,-72,-48,-24 \
      --out artifacts/diagnostics/survivorship_bias.json \
      --md analysis/survivorship_bias.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
US_PER_HOUR = 3600 * 1_000_000
US_PER_DAY = 24 * US_PER_HOUR


def _resolve(value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else ROOT / p


def _first_messages(history_path: Path) -> pl.DataFrame:
    """Первое в истории сообщение по каждой паре (user, item) с attrs события."""
    fm = (
        pl.scan_parquet(history_path)
        .filter(pl.col("event_type") == "first_text_message")
        .select(
            [
                "user_id",
                "item_id",
                "event_time_offset_us",
                "microcat_id",
                "region_id",
            ]
        )
        .collect()
    )
    return (
        fm.sort(["user_id", "item_id", "event_time_offset_us"])
        .group_by(["user_id", "item_id"], maintain_order=True)
        .first()
        .rename(
            {
                "event_time_offset_us": "t_first",
                "microcat_id": "target_microcat_id",
                "region_id": "target_region_id",
            }
        )
    )


def _requests_for_cutoff(history_path: Path, catalog: pl.DataFrame, cutoff_us: int) -> pl.DataFrame:
    """Запросы отсечки: последний view пары (user, anchor) в окне (T0-6ч, T0]."""
    req_start = cutoff_us - 6 * US_PER_HOUR
    req = (
        pl.scan_parquet(history_path)
        .filter(
            (pl.col("event_type") == "view")
            & (pl.col("event_time_offset_us") > req_start)
            & (pl.col("event_time_offset_us") <= cutoff_us)
        )
        .select(["user_id", "item_id", "event_time_offset_us"])
        .collect()
    )
    req = (
        req.group_by(["user_id", "item_id"])
        .agg(pl.col("event_time_offset_us").max().alias("anchor_view_offset_us"))
        .rename({"item_id": "anchor_item_id"})
    )
    anchor_attrs = catalog.select(
        [
            pl.col("item_id").alias("anchor_item_id"),
            pl.col("microcat_id").alias("anchor_microcat_id"),
            pl.col("region_id").alias("anchor_region_id"),
        ]
    )
    req = req.join(anchor_attrs, on="anchor_item_id", how="left").filter(
        pl.col("anchor_microcat_id").is_not_null()
        & pl.col("anchor_region_id").is_not_null()
    )
    return req


def _target_pairs(
    req: pl.DataFrame,
    fm_window: pl.DataFrame,
    catalog: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Пары запрос-цель до фильтра каталога (pre) и после (post).

    post в точности повторяет `build_historical_split`: inner join с текущим
    catalog.parquet и проверка microcat/region по каталогу.
    """
    base = req.join(fm_window, on="user_id", how="inner").filter(
        pl.col("target_item_id") != pl.col("anchor_item_id")
    )
    base = base.with_columns(
        pl.concat_str(
            [
                pl.lit("r_"),
                pl.col("user_id").cast(pl.Utf8),
                pl.lit("_"),
                pl.col("anchor_item_id").cast(pl.Utf8),
            ]
        ).alias("request_id")
    )
    # pre: метаданные цели из события истории; не требуем наличия в каталоге.
    pre = base.filter(
        (pl.col("target_microcat_id") == pl.col("anchor_microcat_id"))
        & (pl.col("target_region_id") == pl.col("anchor_region_id"))
    ).select(
        [
            "request_id",
            "user_id",
            "anchor_item_id",
            "target_item_id",
        ]
    )
    # post: как build_historical_split — inner join с catalog.parquet.
    cat_attrs = catalog.select(
        [
            pl.col("item_id").alias("target_item_id"),
            pl.col("microcat_id").alias("cat_microcat_id"),
            pl.col("region_id").alias("cat_region_id"),
        ]
    )
    post = (
        base.join(cat_attrs, on="target_item_id", how="inner")
        .filter(
            (pl.col("cat_microcat_id") == pl.col("anchor_microcat_id"))
            & (pl.col("cat_region_id") == pl.col("anchor_region_id"))
        )
        .select(["request_id", "user_id", "anchor_item_id", "target_item_id"])
        .unique(subset=["request_id", "target_item_id"])
    )
    pre = pre.unique(subset=["request_id", "target_item_id"])
    return pre, post


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cutoffs",
        default="-168,-144,-120,-96,-72,-48,-24",
        help="список отсечек в часах через запятую",
    )
    parser.add_argument("--history", default="data/history.parquet")
    parser.add_argument("--catalog", default="data/catalog.parquet")
    parser.add_argument("--out", default="artifacts/diagnostics/survivorship_bias.json")
    parser.add_argument("--md", default="analysis/survivorship_bias.md")
    args = parser.parse_args(argv)

    history_path = _resolve(args.history)
    catalog_path = _resolve(args.catalog)
    cutoffs = [float(x.strip()) for x in str(args.cutoffs).split(",") if x.strip()]

    catalog = pl.read_parquet(catalog_path, columns=["item_id", "microcat_id", "region_id"])
    fm = _first_messages(history_path)
    print(f"[surv] first_text_message pairs={fm.height}", flush=True)

    rows = []
    for cutoff_h in cutoffs:
        cutoff_us = int(cutoff_h * US_PER_HOUR)
        t_end = cutoff_us + 24 * US_PER_HOUR
        fm_window = (
            fm.filter(
                (pl.col("t_first") > cutoff_us) & (pl.col("t_first") <= t_end)
            )
            .select(
                [
                    "user_id",
                    pl.col("item_id").alias("target_item_id"),
                    "t_first",
                    "target_microcat_id",
                    "target_region_id",
                ]
            )
        )
        req = _requests_for_cutoff(history_path, catalog, cutoff_us)
        pre, post = _target_pairs(req, fm_window, catalog)

        req_pre = pre["request_id"].n_unique()
        req_post = post["request_id"].n_unique()
        pairs_pre = pre.height
        pairs_post = post.height
        lost_pairs = max(pairs_pre - pairs_post, 0)
        missing_share = lost_pairs / max(pairs_pre, 1)
        req_pre_set = set(pre["request_id"].unique().to_list())
        req_post_set = set(post["request_id"].unique().to_list())
        lost_req = len(req_pre_set - req_post_set)
        lost_req_share = lost_req / max(len(req_pre_set), 1)
        # Дополнительно: все пары, где target_item вообще отсутствует в каталоге
        cat_ids = catalog.select("item_id").with_columns(pl.lit(1, dtype=pl.Int8).alias("_in_cat"))
        missing_item_pairs = (
            pre.select(["request_id", "target_item_id"])
            .join(cat_ids, left_on="target_item_id", right_on="item_id", how="left")
            .filter(pl.col("_in_cat").is_null())
            .height
        )
        rows.append(
            {
                "cutoff_hours": cutoff_h,
                "rel_day_before_collection": round(-cutoff_h / 24.0, 2),
                "requests_in_window": req.height,
                "target_pairs_pre_catalog": pairs_pre,
                "target_pairs_post_catalog": pairs_post,
                "missing_target_pairs": lost_pairs,
                "missing_target_pair_share": round(missing_share, 6),
                "missing_pairs_item_absent_in_catalog": int(missing_item_pairs),
                "positive_requests_pre_catalog": req_pre,
                "positive_requests_post_catalog": req_post,
                "lost_positive_requests": lost_req,
                "lost_positive_request_share": round(lost_req_share, 6),
                "targets_per_positive_request_post": round(
                    pairs_post / max(req_post, 1), 3
                ),
            }
        )
        print(
            f"[surv] T0={cutoff_h:+.0f}ч req={req.height} "
            f"pos_pre={req_pre} pos_post={req_post} "
            f"pairs_pre={pairs_pre} pairs_post={pairs_post} "
            f"miss_pairs={missing_share:.4f} miss_req={lost_req_share:.4f}",
            flush=True,
        )

    out_path = _resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "note": "cutoffs relative to collection time; absolute weekday is not recoverable",
        "rows": rows,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.md:
        md_lines = [
            "# Survivorship bias в исторической валидации",
            "",
            "_Сгенерировано `tools/diagnose_survivorship.py`._",
            "",
            "`positive_*_pre_catalog` использует метаданные цели из `history.parquet` без",
            "фильтра по `catalog.parquet`; `post_catalog` повторяет `build_historical_split`",
            "(inner join с текущим каталогом на момент `t=0`). Разница — доля целей,",
            "потерянных из-за того, что объявление отсутствует в каталоге на `t=0`.",
            "Абсолютный день недели не восстанавливается: времена заданы смещением от",
            "момента сбора датасета.",
            "",
            "| T0, ч | суток до 0 | запросов | pos pre | pos post | пар pre | пар post | потеряно пар | потеряно pos-запросов | целей на pos-запрос |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            md_lines.append(
                f"| {r['cutoff_hours']:+.0f} | {r['rel_day_before_collection']:.2f} | "
                f"{r['requests_in_window']} | {r['positive_requests_pre_catalog']} | "
                f"{r['positive_requests_post_catalog']} | {r['target_pairs_pre_catalog']} | "
                f"{r['target_pairs_post_catalog']} | {r['missing_target_pair_share']:.2%} | "
                f"{r['lost_positive_request_share']:.2%} | "
                f"{r['targets_per_positive_request_post']:.2f} |"
            )
        md_path = _resolve(args.md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print(f"[surv] wrote {md_path}", flush=True)
    print(f"[surv] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
