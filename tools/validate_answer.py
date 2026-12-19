#!/usr/bin/env python3
"""Проверить файл ответа на формат и ограничения выдачи.

Проверяется:
- UTF-8, заголовок `request_id,item_ids`;
- все запросы из requests-файла покрыты ровно один раз, без лишних request_id;
- в каждой строке <= 10 уникальных item_id;
- item_id есть в каталоге;
- совпадают microcat_id и region_id с anchor;
- item_id != anchor_item_id;
- нет first_text_message у пользователя по item_id в истории (опционально).

Пример:
    uv run python tools/validate_answer.py answer.csv --requests requests.parquet --max-size-mb 5
    uv run python tools/validate_answer.py answer_extra.csv --requests requests_extra.parquet --skip-messaged-check
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import polars as pl  # noqa: E402

from avito_i2i.core.paths import data_dir, data_file  # noqa: E402


def _resolve_path(value: str, explicit_data_dir: str | None) -> Path:
    p = Path(value).expanduser()
    if p.is_absolute():
        return p
    base = Path(explicit_data_dir).expanduser().resolve() if explicit_data_dir else data_dir()
    return base / p


def _chunk(iterable, size: int):
    chunk = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def validate(
    answer_path: Path,
    requests_path: Path,
    *,
    data_dir_override: str | None = None,
    catalog_path: Path | None = None,
    history_path: Path | None = None,
    skip_messaged_check: bool = False,
    max_size_mb: float | None = None,
    max_errors: int = 20,
    chunk_size: int = 50_000,
) -> tuple[int, list[str]]:
    """Вернуть (количество ошибок, список сообщений)."""
    errors: list[str] = []

    def add_error(msg: str) -> None:
        if len(errors) < max_errors:
            errors.append(msg)

    if max_size_mb is not None:
        size_mb = answer_path.stat().st_size / (1024 * 1024)
        if size_mb > max_size_mb:
            add_error(f"Размер файла {size_mb:.2f} МБ превышает лимит {max_size_mb} МБ")

    if catalog_path is None:
        catalog_path = _resolve_path("catalog.parquet", data_dir_override)
    if history_path is None:
        history_path = _resolve_path("history.parquet", data_dir_override)

    # Ожидаемые запросы и атрибуты anchor.
    cat_cols = pl.read_parquet(catalog_path, columns=["item_id", "microcat_id", "region_id"]).rename(
        {"item_id": "anchor_item_id", "microcat_id": "a_mc", "region_id": "a_reg"}
    )
    req = pl.read_parquet(requests_path, columns=["request_id", "user_id", "anchor_item_id"])
    req = req.join(cat_cols, on="anchor_item_id", how="left")
    expected_ids = set(req["request_id"].to_list())

    messaged = None
    if not skip_messaged_check:
        messaged = (
            pl.scan_parquet(history_path)
            .filter(pl.col("event_type") == "first_text_message")
            .select(["user_id", "item_id"])
            .unique()
            .collect()
        )

    catalog = (
        pl.read_parquet(catalog_path, columns=["item_id", "microcat_id", "region_id"])
        .rename({"microcat_id": "c_mc", "region_id": "c_reg"})
        .with_columns(pl.lit(True).alias("_cat_present"))
    )

    # 1) Читаем и проверяем формат файла построчно.
    seen_request_ids: set[str] = set()
    occurrences: list[tuple[str, int, int]] = []
    parsed_rows = 0
    total_items = 0

    try:
        with answer_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            try:
                header = next(reader)
            except StopIteration:
                add_error("Файл пуст: нет заголовка")
                return len(errors), errors
            if header != ["request_id", "item_ids"]:
                add_error(f"Неверный заголовок: {header!r}; ожидается ['request_id', 'item_ids']")
                return len(errors), errors

            for line_no, row in enumerate(reader, start=2):
                parsed_rows += 1
                if len(row) != 2:
                    add_error(f"Строка {line_no}: ожидается 2 колонки, получено {len(row)}")
                    continue
                request_id, item_field = row[0].strip(), row[1].strip()
                if request_id == "":
                    add_error(f"Строка {line_no}: пустой request_id")
                    continue
                if request_id in seen_request_ids:
                    add_error(f"Строка {line_no}: дублирующийся request_id {request_id!r}")
                    continue
                seen_request_ids.add(request_id)

                if item_field == "":
                    items: list[int] = []
                else:
                    tokens = item_field.split(" ")
                    items = []
                    for token in tokens:
                        if token == "":
                            add_error(f"Строка {line_no} ({request_id}): пустой токен (лишний пробел?)")
                            continue
                        try:
                            items.append(int(token))
                        except ValueError:
                            add_error(f"Строка {line_no} ({request_id}): нецелый item_id {token!r}")

                if len(items) > 10:
                    add_error(f"Строка {line_no} ({request_id}): {len(items)} item_id > 10")
                if len(set(items)) != len(items):
                    add_error(f"Строка {line_no} ({request_id}): дубли item_id внутри строки")
                total_items += len(items)
                for pos, item_id in enumerate(items):
                    occurrences.append((request_id, item_id, pos))
    except UnicodeDecodeError as exc:
        add_error(f"Файл не в UTF-8: {exc}")
        return len(errors), errors
    except OSError as exc:
        add_error(f"Не удалось прочитать файл: {exc}")
        return len(errors), errors

    missing = expected_ids - seen_request_ids
    extra = seen_request_ids - expected_ids
    if missing:
        add_error(f"Нет строк для {len(missing)} request_id из requests (пример: {sorted(missing)[:3]})")
    if extra:
        add_error(f"Лишние request_id, которых нет в requests: {len(extra)} (пример: {sorted(extra)[:3]})")

    # 2) Векторные проверки ограничений по чанкам item-строк.
    req_attrs = req.select(["request_id", "user_id", "anchor_item_id", "a_mc", "a_reg"])
    for chunk in _chunk(occurrences, chunk_size):
        df = pl.DataFrame(chunk, schema=["request_id", "item_id", "pos"], orient="row")
        df = df.join(req_attrs, on="request_id", how="left")
        df = df.join(catalog, on="item_id", how="left")

        n_missing_item = df["_cat_present"].is_null().sum()
        if n_missing_item:
            add_error(f"item_id отсутствует в каталоге: {n_missing_item} вхождений")
        bad = df.filter(
            pl.col("item_id") == pl.col("anchor_item_id")
        )
        if bad.height:
            add_error(f"anchor_item_id попал в рекомендации: {bad.height} вхождений (пример: {bad['request_id'][0]})")
        bad = df.filter(
            pl.col("_cat_present").is_not_null()
            & (pl.col("c_mc").is_null() | (pl.col("c_mc") != pl.col("a_mc")))
        )
        if bad.height:
            add_error(f"microcat_id не совпадает с anchor: {bad.height} вхождений (пример: {bad['request_id'][0]})")
        bad = df.filter(
            pl.col("_cat_present").is_not_null()
            & (pl.col("c_reg").is_null() | (pl.col("c_reg") != pl.col("a_reg")))
        )
        if bad.height:
            add_error(f"region_id не совпадает с anchor: {bad.height} вхождений (пример: {bad['request_id'][0]})")

        if messaged is not None:
            bad_msg = df.join(messaged.with_columns(pl.lit(1).alias("_is_msg")), on=["user_id", "item_id"], how="left")
            n_msg = bad_msg["_is_msg"].is_not_null().sum()
            if n_msg:
                ex = bad_msg.filter(pl.col("_is_msg").is_not_null())["request_id"][0]
                add_error(f"item_id, по которому пользователь уже писал продавцу: {n_msg} вхождений (пример: {ex})")

    if len(errors) == 0:
        print(
            f"OK: {answer_path} — строк {parsed_rows}, item_id {total_items}, "
            f"запросов {len(expected_ids)}, размер {answer_path.stat().st_size / (1024 * 1024):.2f} МБ"
        )
    else:
        print(f"ОШИБКИ: {len(errors)} (показаны первые {min(len(errors), max_errors)}):")
        for msg in errors:
            print("  -", msg)

    return len(errors), errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answer", help="путь к answer.csv / answer_extra.csv")
    parser.add_argument("--requests", default="requests.parquet", help="файл запросов (имя в data или путь)")
    parser.add_argument("--data-dir", default=None, help="переопределить каталог данных")
    parser.add_argument("--catalog", default=None, help="путь к catalog.parquet")
    parser.add_argument("--history", default=None, help="путь к history.parquet")
    parser.add_argument("--skip-messaged-check", action="store_true", help="не проверять first_text_message по истории")
    parser.add_argument("--max-size-mb", type=float, default=None, help="лимит размера файла, МБ (например, 5 для answer.csv)")
    parser.add_argument("--max-errors", type=int, default=20)
    args = parser.parse_args(argv)

    answer_path = Path(args.answer)
    if not answer_path.exists():
        print(f"Файл не найден: {answer_path}")
        return 2
    catalog_path = Path(args.catalog) if args.catalog else None
    history_path = Path(args.history) if args.history else None
    requests_path = _resolve_path(args.requests, args.data_dir)
    n_errors, _ = validate(
        answer_path,
        requests_path,
        data_dir_override=args.data_dir,
        catalog_path=catalog_path,
        history_path=history_path,
        skip_messaged_check=args.skip_messaged_check,
        max_size_mb=args.max_size_mb,
        max_errors=args.max_errors,
    )
    return 0 if n_errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
