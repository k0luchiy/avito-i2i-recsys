#!/usr/bin/env python3
"""Пересобрать таблицу гипотез в HYPOTHESES.md из configs/E-*/README.md.

Пример:
    uv run python tools/hypotheses.py
    uv run python tools/hypotheses.py --check
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avito_i2i.tracking.frontmatter import parse_frontmatter  # noqa: E402


def parse_hypotheses(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if "<!-- table:start -->" in text and "<!-- table:end -->" in text:
        text = text.split("<!-- table:start -->", 1)[1].split("<!-- table:end -->", 1)[1]
    pattern = re.compile(r"^## (H-\d+)\s+—\s+(.*)$", flags=re.MULTILINE)
    matches = list(pattern.finditer(text))
    result: list[dict[str, Any]] = []
    for i, m in enumerate(matches):
        body = text[m.end() : matches[i + 1].start() if i + 1 < len(matches) else len(text)]
        fields: dict[str, str] = {}
        for field in ("Почему", "Ожидание", "Цена", "Контроль"):
            fm = re.search(rf"[-*]\s*{field}:\s*(.*)", body)
            fields[field] = fm.group(1).strip() if fm else ""
        result.append({"id": m.group(1), "title": m.group(2).strip(), **fields})
    return result


def load_experiments(configs_dir: Path) -> list[dict[str, Any]]:
    experiments: list[dict[str, Any]] = []
    for readme in sorted(configs_dir.glob("E-*/README.md")):
        try:
            fm = parse_frontmatter(readme.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"WARN: не удалось прочитать frontmatter {readme}: {exc}", file=sys.stderr)
            continue
        if not fm.get("id"):
            fm["id"] = readme.parent.name
        fm["_path"] = readme
        experiments.append(fm)
    return experiments


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def hypothesis_status(hyps: list[dict[str, Any]]) -> str:
    if not hyps:
        return "идея"
    decisions = [str(h.get("decision")).lower() if h.get("decision") is not None else None for h in hyps]
    statuses = [str(h.get("status")).lower() if h.get("status") is not None else None for h in hyps]
    if any(d == "accepted" for d in decisions):
        return "подтверждена"
    if all(d == "rejected" for d in decisions):
        return "отклонена"
    if any(d is None or d == "" or s in ("planned", "running") for d, s in zip(decisions, statuses)):
        return "в работе"
    return "неоднозначно"


def _fmt_num(value: Any, digits: int = 4) -> str:
    try:
        if value is None or value == "":
            return "—"
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_delta(exp: dict[str, Any]) -> str:
    delta = exp.get("delta")
    if delta is None:
        return "—"
    sign = "+" if float(delta) > 0 else ""
    ci = exp.get("delta_ci95")
    res = f"{sign}{float(delta):.4f}"
    if isinstance(ci, (list, tuple)) and len(ci) == 2:
        res += f" [{float(ci[0]):+.4f}, {float(ci[1]):+.4f}]"
    elif ci is not None:
        res += f" {ci}"
    return res


def _escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def render_table(hypotheses: list[dict[str, Any]], experiments: list[dict[str, Any]]) -> str:
    by_h: dict[str, list[dict[str, Any]]] = {}
    for exp in experiments:
        for hid in _as_list(exp.get("hypothesis")):
            by_h.setdefault(str(hid), []).append(exp)
    lines = [
        "| ID | Гипотеза | Ожидание | Цена | Статус | Эксперименты | NDCG@10 | Recall@100 | Δ к baseline (95% CI) |",
        "|---|---|---|---|---|---|---:|---:|---:|",
    ]
    for h in hypotheses:
        hid = h["id"]
        exps = sorted(by_h.get(hid, []), key=lambda e: str(e.get("created") or ""))
        status = hypothesis_status(exps)
        exp_links = "<br>".join(f"[{e['id']}](configs/{e['id']}/README.md)" for e in exps) or "—"
        ndcgs = "<br>".join(_fmt_num(e.get("val_ndcg")) for e in exps) or "—"
        recalls = "<br>".join(_fmt_num(e.get("recall_at_100")) for e in exps) or "—"
        deltas = "<br>".join(_fmt_delta(e) for e in exps) or "—"
        # Выделим лучший NDCG@10 жирным, если экспериментов несколько.
        numeric = [(i, e.get("val_ndcg")) for i, e in enumerate(exps) if isinstance(e.get("val_ndcg"), (int, float))]
        if len(numeric) > 1:
            best_i = max(numeric, key=lambda x: x[1])[0]
            parts = [_fmt_num(e.get("val_ndcg")) for e in exps]
            parts[best_i] = f"**{parts[best_i]}**"
            ndcgs = "<br>".join(parts)
        lines.append(
            "| "
            + " | ".join(
                [
                    hid,
                    _escape(f"{h['title']}"),
                    _escape(h.get("Ожидание", "")) or "—",
                    _escape(h.get("Цена", "")) or "—",
                    status,
                    exp_links,
                    ndcgs,
                    recalls,
                    deltas,
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def update_hypotheses_file(path: Path, hyps_path: Path, configs_dir: Path, *, check: bool = False) -> bool:
    text = path.read_text(encoding="utf-8")
    hypotheses = parse_hypotheses(path)
    experiments = load_experiments(configs_dir)
    table = render_table(hypotheses, experiments)
    pattern = re.compile(r"(<!-- table:start -->)(.*?)(<!-- table:end -->)", flags=re.DOTALL)
    if not pattern.search(text):
        raise ValueError("В HYPOTHESES.md не найдены маркеры table:start/table:end")
    new_text = pattern.sub(lambda m: f"{m.group(1)}\n{table}\n{m.group(3)}", text)
    if check:
        return new_text == text
    path.write_text(new_text, encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hypotheses", default=str(ROOT / "HYPOTHESES.md"))
    parser.add_argument("--configs", default=str(ROOT / "configs"))
    parser.add_argument("--check", action="store_true", help="только проверить актуальность таблицы")
    args = parser.parse_args(argv)
    ok = update_hypotheses_file(Path(args.hypotheses), Path(args.hypotheses), Path(args.configs), check=args.check)
    if args.check:
        if not ok:
            print("Таблица HYPOTHESES.md устарела: запустите tools/hypotheses.py")
            return 1
        print("HYPOTHESES.md актуален")
        return 0
    print("HYPOTHESES.md обновлён")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
