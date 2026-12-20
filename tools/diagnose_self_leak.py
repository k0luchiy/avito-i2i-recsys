#!/usr/bin/env python3
"""Диагностика потенциальной само-утечки при общем снапшоте S = T0.

В `H-034+` пользовательская история режется по `anchor_view_offset_us`, но
глобальные графы/статистики строятся на `S = T0` и включают события
пользователя из `(anchor_view_offset_us, T0]`. Скрипт на валидационной
отсечке (`T0 = -96ч` по умолчанию) оценивает масштаб канала:

  * доля положительных запросов, у которых пользователь совершал события в
    том же `(microcat_id, region_id)` после просмотра anchor и до T0;
  * доля пар запрос-цель, по которым пользователь сам взаимодействовал с
    целевым объявлением в `(t_req, T0]` (это событие скрыто от user_history,
    но попадает в item-статистики/графики/liveness);
  * доля пар запрос-цель, где anchor и цель одновременно попадают в последние
    10 уникальных объявлений пользователя в 24ч окне графа `short24`
    (self-edge в графе).

Запуск:
  uv run python tools/diagnose_self_leak.py \
      --val-requests artifacts/cluster_upload/val_requests.parquet \
      --val-targets artifacts/cluster_upload/val_targets.parquet \
      --cutoff-hours -96 \
      --out artifacts/diagnostics/self_leak_s_t0.json \
      --md analysis/self_leak_s_t0.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
US_PER_HOUR = 3600 * 1_000_000


def _resolve(value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else ROOT / p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", default="data/history.parquet")
    parser.add_argument("--catalog", default="data/catalog.parquet")
    parser.add_argument(
        "--val-requests", default="artifacts/cluster_upload/val_requests.parquet"
    )
    parser.add_argument(
        "--val-targets", default="artifacts/cluster_upload/val_targets.parquet"
    )
    parser.add_argument("--cutoff-hours", type=float, default=-96.0)
    parser.add_argument("--graph-window-hours", type=float, default=24.0)
    parser.add_argument(
        "--out", default="artifacts/diagnostics/self_leak_s_t0.json"
    )
    parser.add_argument("--md", default="analysis/self_leak_s_t0.md")
    args = parser.parse_args(argv)

    history_path = _resolve(args.history)
    cutoff_us = int(args.cutoff_hours * US_PER_HOUR)
    req = pl.read_parquet(
        _resolve(args.val_requests),
        columns=[
            "request_id",
            "user_id",
            "anchor_item_id",
            "anchor_view_offset_us",
            "anchor_microcat_id",
            "anchor_region_id",
        ],
    )
    targets = pl.read_parquet(
        _resolve(args.val_targets),
        columns=["request_id", "user_id", "target_item_id"],
    )
    users = req["user_id"].unique().to_list()
    min_t_req = int(req["anchor_view_offset_us"].min())
    window_start = cutoff_us - int(args.graph_window_hours * US_PER_HOUR)

    # События целевых пользователей в окне (min_t_req, T0] (само-события после
    # запроса) и в 24ч окне графа (window_start, T0].
    events_after = (
        pl.scan_parquet(history_path)
        .filter(
            pl.col("user_id").is_in(users)
            & (pl.col("event_time_offset_us") > min_t_req)
            & (pl.col("event_time_offset_us") <= cutoff_us)
            & pl.col("event_type").is_in(["view", "favorite", "first_text_message"])
        )
        .select(
            [
                "user_id",
                "item_id",
                "event_type",
                "event_time_offset_us",
                "microcat_id",
                "region_id",
            ]
        )
        .collect()
    )
    print(f"[leak] user events in (min_t_req, T0]={events_after.height}", flush=True)

    # 1) Любые собственные события после anchor и до T0 (в том же бакете).
    req_events = req.join(events_after, on="user_id", how="inner").filter(
        (pl.col("event_time_offset_us") > pl.col("anchor_view_offset_us"))
        & (pl.col("microcat_id") == pl.col("anchor_microcat_id"))
        & (pl.col("region_id") == pl.col("anchor_region_id"))
    )
    n_req = req.height
    req_with_any = req_events["request_id"].n_unique()
    req_with_view = (
        req_events.filter(pl.col("event_type") == "view")["request_id"].n_unique()
    )
    req_with_fav = (
        req_events.filter(pl.col("event_type") == "favorite")["request_id"].n_unique()
    )
    req_with_msg = (
        req_events.filter(pl.col("event_type") == "first_text_message")[
            "request_id"
        ].n_unique()
    )

    # 2) Сам пользователь взаимодействовал с target_item в (t_req, T0].
    tg_after = targets.join(
        req.select(["request_id", "anchor_view_offset_us"]),
        on="request_id",
        how="left",
    ).join(
        events_after.with_columns(pl.col("event_time_offset_us").alias("_ev_t")),
        left_on=["user_id", "target_item_id"],
        right_on=["user_id", "item_id"],
        how="inner",
    ).filter(pl.col("_ev_t") > pl.col("anchor_view_offset_us"))
    n_pairs = targets.height
    pairs_self_after = (
        tg_after.select(["request_id", "target_item_id"]).unique().height
    )
    pairs_self_view = (
        tg_after.filter(pl.col("event_type") == "view")
        .select(["request_id", "target_item_id"])
        .n_unique()
    )
    pairs_self_fav = (
        tg_after.filter(pl.col("event_type") == "favorite")
        .select(["request_id", "target_item_id"])
        .n_unique()
    )
    pairs_self_msg = (
        tg_after.filter(pl.col("event_type") == "first_text_message")
        .select(["request_id", "target_item_id"])
        .n_unique()
    )

    # 3) self-edge в short24-графе: anchor и target — оба в последних 10
    # уникальных item пользователя за 24ч до T0.
    events_24h = (
        pl.scan_parquet(history_path)
        .filter(
            pl.col("user_id").is_in(users)
            & (pl.col("event_time_offset_us") > window_start)
            & (pl.col("event_time_offset_us") <= cutoff_us)
            & pl.col("event_type").is_in(["view", "favorite", "first_text_message"])
        )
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
    # Для каждого (user, group, item) — последнее время; последние 10 по времени.
    sess = (
        events_24h.group_by(
            ["user_id", "microcat_id", "region_id", "item_id"]
        )
        .agg(pl.col("event_time_offset_us").max().alias("last_ts"))
        .sort(["user_id", "microcat_id", "region_id", "last_ts", "item_id"])
        .with_columns(
            pl.col("item_id")
            .cum_count()
            .over(["user_id", "microcat_id", "region_id"])
            .alias("_pos")
        )
    )
    sess_sizes = sess.group_by(["user_id", "microcat_id", "region_id"]).agg(
        pl.len().alias("_n")
    )
    sess = sess.join(sess_sizes, on=["user_id", "microcat_id", "region_id"]).filter(
        (pl.col("_pos") > pl.col("_n") - 10) & (pl.col("_n") >= 2)
    )
    sess_items = {
        (int(r["user_id"]), int(r["microcat_id"]), int(r["region_id"])): (
            set(int(x) for x in r["items"]),
            int(r["max_ts"]),
        )
        for r in sess.group_by(["user_id", "microcat_id", "region_id"])
        .agg(
            [
                pl.col("item_id").alias("items"),
                pl.col("last_ts").max().alias("max_ts"),
            ]
        )
        .iter_rows(named=True)
    }
    req_meta = {
        str(r["request_id"]): (
            int(r["user_id"]),
            int(r["anchor_item_id"]),
            int(r["anchor_microcat_id"]),
            int(r["anchor_region_id"]),
            int(r["anchor_view_offset_us"]),
        )
        for r in req.iter_rows(named=True)
    }
    self_edge_pairs = 0
    self_edge_after_anchor_pairs = 0
    for r in targets.iter_rows(named=True):
        rid = str(r["request_id"])
        uid, anchor, mc, rg, t_req = req_meta[rid]
        got = sess_items.get((uid, mc, rg))
        if got is None:
            continue
        items, max_ts = got
        if anchor in items and int(r["target_item_id"]) in items:
            self_edge_pairs += 1
            if max_ts > t_req:
                self_edge_after_anchor_pairs += 1

    summary = {
        "cutoff_hours": args.cutoff_hours,
        "requests": n_req,
        "requests_with_self_event_same_group_after_anchor": req_with_any,
        "share_requests_with_self_event": round(req_with_any / max(n_req, 1), 6),
        "requests_with_self_view": req_with_view,
        "requests_with_self_fav": req_with_fav,
        "requests_with_self_msg": req_with_msg,
        "target_pairs": n_pairs,
        "target_pairs_self_event_after_anchor": pairs_self_after,
        "share_target_pairs_self_event_after_anchor": round(
            pairs_self_after / max(n_pairs, 1), 6
        ),
        "target_pairs_self_view_after_anchor": pairs_self_view,
        "target_pairs_self_fav_after_anchor": pairs_self_fav,
        "target_pairs_self_msg_after_anchor": pairs_self_msg,
        "share_target_pairs_self_event": round(pairs_self_after / max(n_pairs, 1), 6),
        "target_pairs_both_in_user_short24_top10": self_edge_pairs,
        "share_target_pairs_self_short24_edge": round(
            self_edge_pairs / max(n_pairs, 1), 6
        ),
        "target_pairs_self_short24_edge_with_event_after_anchor": self_edge_after_anchor_pairs,
    }
    out_path = _resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    if args.md:
        md = [
            "# Потенциальная само-утечка при S = T0",
            "",
            "_Сгенерировано `tools/diagnose_self_leak.py`._",
            "",
            f"Отсечка `T0 = {args.cutoff_hours:+.0f}ч`, валидационные запросы/цели.",
            "",
            "| Показатель | Значение | Доля |",
            "|---|---:|---:|",
            f"| Запросы с событиями пользователя в (t_req, T0] в том же бакете | {req_with_any} / {n_req} | {req_with_any / max(n_req, 1):.2%} |",
            f"| Пары запрос–цель, где юзер сам взаимодействовал с целью в (t_req, T0] | {pairs_self_after} / {n_pairs} | {pairs_self_after / max(n_pairs, 1):.2%} |",
            f"| ... view | {pairs_self_view} / {n_pairs} | {pairs_self_view / max(n_pairs, 1):.2%} |",
            f"| ... favorite | {pairs_self_fav} / {n_pairs} | {pairs_self_fav / max(n_pairs, 1):.2%} |",
            f"| ... first_text_message | {pairs_self_msg} / {n_pairs} | {pairs_self_msg / max(n_pairs, 1):.2%} |",
            f"| Пары, где anchor и цель оба в последних 10 item пользователя за 24ч (self-edge) | {self_edge_pairs} / {n_pairs} | {self_edge_pairs / max(n_pairs, 1):.2%} |",
            f"| ... из них с событием по цели после anchor | {self_edge_after_anchor_pairs} / {n_pairs} | {self_edge_after_anchor_pairs / max(n_pairs, 1):.2%} |",
            "",
            "Это диагностика масштаба канала, а не доказательство того, что весь эффект",
            "`H-034` объясняется само-утечкой: события после `t_req` попадают в глобальные",
            "агрегаты/графы и могут влиять на признаки через liveness/статистики.",
        ]
        md_path = _resolve(args.md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"[leak] wrote {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
