#!/usr/bin/env python3
"""Финальный инференс: генерация answer.csv и answer_extra.csv.

Использует подтверждённый пайплайн кандидатогенерации без обучения ранкера:
event-weighted co-visitation граф v2 (7д + предыдущие 7д × 0.5), прямую историю
пользователя, recent-popularity (views за 24ч до снапшота) в локации и группе;
слияние с приоритетом
`user_history → anchor_i2i → location_popularity → group_popularity` → top-10.

Пример:
    uv run python tools/predict.py
    uv run python tools/predict.py --limit 3000 --output artifacts/smoke_extra.csv --output-subset ""
    uv run python tools/predict.py --popularity-window-hours 0   # all-time popularity
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import polars as pl  # noqa: E402

from avito_i2i.core.paths import data_file  # noqa: E402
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
from avito_i2i.validation.splits import US_PER_HOUR  # noqa: E402

EVENT_WEIGHTS = {"view": 1.0, "favorite": 2.0, "first_text_message": 4.0}


def _attach_anchor_attrs(req: pl.DataFrame, catalog: pl.DataFrame) -> pl.DataFrame:
    attrs = catalog.select(["item_id", "microcat_id", "region_id", "location_id"]).rename(
        {
            "item_id": "anchor_item_id",
            "microcat_id": "a_mc",
            "region_id": "a_reg",
            "location_id": "a_loc",
        }
    )
    return req.join(attrs, on="anchor_item_id", how="left")


def _history_rankings_chunk(
    events_all: pl.DataFrame,
    req_chunk: pl.DataFrame,
    messaged_chunk: pl.DataFrame,
    *,
    top_k: int = 100,
) -> dict[str, list[int]]:
    users = req_chunk["user_id"].unique().to_list()
    ev = events_all.filter(pl.col("user_id").is_in(users))
    joined = ev.join(
        req_chunk.select(
            [
                "request_id",
                "user_id",
                "anchor_item_id",
                "anchor_view_offset_us",
                "a_mc",
                "a_reg",
            ]
        ),
        on="user_id",
        how="inner",
    )
    joined = joined.filter(
        (pl.col("event_time_offset_us") <= pl.col("anchor_view_offset_us"))
        & (pl.col("microcat_id") == pl.col("a_mc"))
        & (pl.col("region_id") == pl.col("a_reg"))
        & (pl.col("item_id") != pl.col("anchor_item_id"))
    )
    if messaged_chunk.height > 0:
        joined = joined.join(
            messaged_chunk.with_columns(pl.lit(1).alias("_msg")),
            on=["user_id", "item_id"],
            how="left",
        ).filter(pl.col("_msg").is_null()).drop("_msg")
    if joined.height == 0:
        return {}
    agg = (
        joined.group_by(["request_id", "item_id", "anchor_view_offset_us"])
        .agg(
            [
                pl.len().alias("n_events"),
                pl.col("is_fav").sum().alias("n_fav"),
                pl.col("event_time_offset_us").max().alias("last_t"),
            ]
        )
        .with_columns(
            ((pl.col("anchor_view_offset_us") - pl.col("last_t")) / US_PER_HOUR).alias("age_h")
        )
        .with_columns(
            (
                5.0 * (pl.col("n_fav") > 0).cast(pl.Float64)
                + 3.0 / (1.0 + pl.col("age_h"))
                + pl.col("n_events").cast(pl.Float64).log1p()
            ).alias("score")
        )
        .sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .with_columns(pl.col("item_id").cum_count().over("request_id").alias("_rk"))
        .filter(pl.col("_rk") <= top_k)
    )
    result: dict[str, list[int]] = {}
    for rid, items in (
        agg.group_by("request_id", maintain_order=True)
        .agg(pl.col("item_id").implode().alias("items"))
        .iter_rows()
    ):
        result[str(rid)] = [int(x) for x in items]
    return result


def _i2i_rankings_chunk(
    req_chunk: pl.DataFrame,
    neighbor_lists: dict[int, list[int]],
    messaged_by_user: dict[int, set[int]],
    *,
    top_k: int = 100,
) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for row in req_chunk.select(["request_id", "user_id", "anchor_item_id"]).iter_rows(named=True):
        anchor = int(row["anchor_item_id"])
        msgs = messaged_by_user.get(int(row["user_id"]), set())
        pool = neighbor_lists.get(anchor, ())
        picked: list[int] = []
        for it in pool:
            if it == anchor or it in msgs:
                continue
            picked.append(int(it))
            if len(picked) >= top_k:
                break
        result[str(row["request_id"])] = picked
    return result


def _merge_priority(
    req_ids: list[str],
    hist: dict[str, list[int]],
    i2i: dict[str, list[int]],
    loc: dict[str, list[int]],
    grp: dict[str, list[int]],
    *,
    top_k: int = 100,
    top_out: int = 10,
) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for rid in req_ids:
        seen: set[int] = set()
        out: list[int] = []
        for src in (hist.get(rid, ()), i2i.get(rid, ()), loc.get(rid, ()), grp.get(rid, ())):
            for it in src:
                it_i = int(it)
                if it_i in seen:
                    continue
                seen.add(it_i)
                out.append(it_i)
                if len(out) >= top_k:
                    break
            if len(out) >= top_k:
                break
        result[rid] = out[:top_out]
    return result


def _write_answer_csv(path: Path, request_ids: list[str], answers: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["request_id", "item_ids"])
        for rid in request_ids:
            writer.writerow([rid, answers.get(str(rid), "")])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-output", default="answer_extra.csv")
    parser.add_argument("--output", default="answer.csv", help="ответ для requests.parquet; пусто — не создавать")
    parser.add_argument("--requests-extra", default="requests_extra.parquet")
    parser.add_argument("--requests", default="requests.parquet")
    parser.add_argument("--limit", type=int, default=0, help="smoke: обработать только первые N запросов")
    parser.add_argument("--chunk-users", type=int, default=15000)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--top-out", type=int, default=10)
    parser.add_argument(
        "--popularity-window-hours",
        type=float,
        default=24.0,
        help="окно recent-popularity в часах до snapshot_cutoff; 0 — вся история до cutoff",
    )
    parser.add_argument("--skip-graph", action="store_true", help="отладка без i2i-графа")
    args = parser.parse_args(argv)

    t0 = time.time()
    catalog = load_catalog(data_file("catalog.parquet"))
    recent_cols = ["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"]
    extra = pl.read_parquet(data_file(args.requests_extra), columns=recent_cols)
    extra = _attach_anchor_attrs(extra, catalog)
    missing_attrs = extra.filter(pl.col("a_mc").is_null() | pl.col("a_reg").is_null()).height
    if missing_attrs:
        raise SystemExit(f"У {missing_attrs} anchor нет microcat/region в каталоге")
    if args.limit > 0:
        extra = extra.head(args.limit)
    requests_ids_extra = extra["request_id"].to_list()
    users = extra["user_id"].unique().to_list()
    print(
        f"[predict] requests={extra.height}, users={len(users)}, time={time.time() - t0:.1f}s",
        flush=True,
    )

    # Причинный общий снапшот на момент отсечения тестового датасета (0).
    # TASK.md разрешает глобальным статистикам/графам cutoff до общего момента
    # отсечения; пользовательская история ниже по-прежнему фильтруется строго
    # по anchor_view_offset_us. H-034 показал значимый рост NDCG@10/Recall@100
    # на свежем общем cutoff (S = T0 против T0 - 6ч).
    snapshot_cutoff_us = 0
    print(f"[predict] snapshot_cutoff={snapshot_cutoff_us / US_PER_HOUR:+.3f}ч", flush=True)

    # 1) Популярность и списки групп на снапшоте (recent-окно, по умолчанию 24ч).
    pop_window_hours = float(args.popularity_window_hours)
    print("[predict] popularity snapshot ...", flush=True)
    counts = build_item_event_counts(
        data_file("history.parquet"),
        snapshot_cutoff_us,
        event_type="view",
        window_hours=pop_window_hours if pop_window_hours > 0 else None,
    )
    print(
        f"[predict] popularity items={counts.height}, window_hours={pop_window_hours:g}",
        flush=True,
    )
    loc_keys = ["microcat_id", "region_id", "location_id"]
    loc_top = build_group_top_items(catalog, counts, top_n_per_group=1000, group_keys=loc_keys)
    loc_lists = group_top_to_lists(loc_top, group_keys=loc_keys)
    grp_keys = ["microcat_id", "region_id"]
    grp_top = build_group_top_items(catalog, counts, top_n_per_group=1000, group_keys=grp_keys)
    grp_lists = group_top_to_lists(grp_top, group_keys=grp_keys)
    del counts, loc_top, grp_top
    print(f"[predict] groups: loc={len(loc_lists)}, grp={len(grp_lists)} ({time.time() - t0:.1f}s)", flush=True)

    # 2) Event-weighted 2-window i2i граф для всех anchor.
    if args.skip_graph:
        graph = pl.DataFrame(
            schema={
                "anchor_item_id": pl.Int32,
                "item_id": pl.Int32,
                "co_count": pl.UInt32,
                "co_weight": pl.Float64,
            }
        )
    else:
        print("[predict] building i2i graph v2 (2 windows) ...", flush=True)
        anchor_ids = extra["anchor_item_id"].unique().to_list()
        graph = build_i2i_graph_weighted(
            data_file("history.parquet"),
            catalog,
            snapshot_cutoff_us,
            window_hours=168.0,
            max_items_per_user_group=10,
            anchor_item_ids=anchor_ids,
            event_weights=EVENT_WEIGHTS,
            older_window_weight=0.5,
        )
        print(f"[predict] graph edges={graph.height} ({time.time() - t0:.1f}s)", flush=True)
    from avito_i2i.candidates.i2i import graph_to_neighbor_lists

    neighbor_lists = graph_to_neighbor_lists(graph, score_col="co_weight" if "co_weight" in graph.columns else "co_count")
    del graph

    # 3) Мессендж-пары (выданная история целиком).
    print("[predict] messaged pairs ...", flush=True)
    messaged = load_first_message_pairs(data_file("history.parquet"), cutoff_us=None)
    messaged = messaged.filter(pl.col("user_id").is_in(users))
    messaged_by_user = messaged_to_dict(messaged, users=users)

    # 4) События view/favorite для пользователей запросов (один проход по истории).
    print("[predict] loading user history events ...", flush=True)
    max_t = int(extra["anchor_view_offset_us"].max())
    cat_attrs = catalog.select(["item_id", "microcat_id", "region_id"])
    events = (
        pl.scan_parquet(data_file("history.parquet"))
        .filter(
            pl.col("user_id").is_in(users)
            & (pl.col("event_time_offset_us") <= max_t)
            & pl.col("event_type").is_in(["view", "favorite"])
        )
        .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
        .collect()
    )
    events = events.with_columns((pl.col("event_type") == "favorite").cast(pl.Int8).alias("is_fav")).drop("event_type")
    events = events.join(cat_attrs, on="item_id", how="inner")
    print(f"[predict] history events={events.height} ({time.time() - t0:.1f}s)", flush=True)

    # 5) Чанки по пользователям.
    users_sorted = sorted(users)
    chunks = [users_sorted[i : i + args.chunk_users] for i in range(0, len(users_sorted), args.chunk_users)]
    answers_str: dict[str, str] = {}
    for ci, chunk_users in enumerate(chunks):
        req_chunk = extra.filter(pl.col("user_id").is_in(chunk_users))
        if req_chunk.height == 0:
            continue
        req_ids_chunk = req_chunk["request_id"].to_list()
        messaged_chunk = messaged.filter(pl.col("user_id").is_in(chunk_users))
        hist = _history_rankings_chunk(events, req_chunk, messaged_chunk, top_k=args.top_k)
        i2i = _i2i_rankings_chunk(req_chunk, neighbor_lists, messaged_by_user, top_k=args.top_k)
        loc = select_top_by_group_popularity(
            req_chunk,
            loc_lists,
            messaged_by_user,
            top_k=args.top_k,
            key_cols=["a_mc", "a_reg", "a_loc"],
        )
        grp = select_top_by_group_popularity(
            req_chunk,
            grp_lists,
            messaged_by_user,
            top_k=args.top_k,
            key_cols=["a_mc", "a_reg"],
        )
        merged = _merge_priority(
            req_ids_chunk, hist, i2i, loc, grp, top_k=args.top_k, top_out=args.top_out
        )
        for rid, items in merged.items():
            answers_str[rid] = " ".join(str(x) for x in items)
        print(
            f"[predict] chunk {ci + 1}/{len(chunks)}: requests={req_chunk.height}, "
            f"users={len(chunk_users)} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        del req_chunk, messaged_chunk, hist, i2i, loc, grp, merged

    # 6) Запись ответов.
    extra_out = Path(args.extra_output)
    _write_answer_csv(extra_out, requests_ids_extra, answers_str)
    print(f"[predict] wrote {extra_out} ({time.time() - t0:.1f}s)", flush=True)

    if args.output:
        subset_path = data_file(args.requests)
        if subset_path.exists():
            sub = pl.read_parquet(subset_path, columns=["request_id"])
            sub_ids = [str(rid) for rid in sub["request_id"].to_list()]
            missing_sub = sum(1 for rid in sub_ids if rid not in answers_str)
            out_path = Path(args.output)
            _write_answer_csv(out_path, sub_ids, answers_str)
            print(
                f"[predict] wrote {out_path} rows={len(sub_ids)} missing={missing_sub} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )
        else:
            print(f"[predict] requests subset не найден: {subset_path}", flush=True)

    print(f"[predict] done in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
