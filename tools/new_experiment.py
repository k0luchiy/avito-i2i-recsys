#!/usr/bin/env python3
"""Создать папку эксперимента `configs/E-YYYYMMDD-slug/` из шаблона.

Пример:
    uv run python tools/new_experiment.py my-idea --hypothesis H-001 --owner me --base validation
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avito_i2i.tracking.frontmatter import parse_frontmatter  # noqa: E402


def _resolve_base(base: str | None, configs_dir: Path, target_dir: Path) -> list[str]:
    """Вернуть список путей для `_base_` относительно папки эксперимента."""
    default_bases = ["../_base_/data.py", "../_base_/validation.py"]
    if not base:
        return default_bases

    base = base.strip()
    candidates: list[Path] = []
    raw = Path(base).expanduser()
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend(
            [
                configs_dir / "_base_" / f"{base.removesuffix('.py')}.py",
                configs_dir / base / "config.py",
                configs_dir / f"{base}.py",
                ROOT / base,
            ]
        )
        if raw.exists():
            candidates.append(raw.resolve())
    for p in candidates:
        if p.exists() and p.is_file():
            rel = os.path.relpath(p.resolve(), target_dir.resolve())
            if p.parent == (configs_dir / "_base_").resolve():
                # Всегда подключаем базовые data-настройки, если выбран другой _base_.
                if p.name != "data.py" and base not in ("data", "data.py"):
                    data_rel = os.path.relpath((configs_dir / "_base_" / "data.py").resolve(), target_dir.resolve())
                    return [data_rel, rel]
            return [rel]
    raise FileNotFoundError(
        f"Не найден базовый конфиг для --base={base!r}. "
        f"Ожидается имя из configs/_base_/, id эксперимента или путь к файлу."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slug", help="короткий slug эксперимента (латиница, цифры, дефисы)")
    parser.add_argument("--hypothesis", default="H-XXX", help="id гипотезы из HYPOTHESES.md")
    parser.add_argument("--owner", default="", help="автор эксперимента")
    parser.add_argument("--base", default=None, help="базовый конфиг: имя из _base_, id эксперимента или путь")
    parser.add_argument("--date", default=None, help="дата в формате YYYYMMDD (по умолчанию сегодня)")
    parser.add_argument("--baseline", default=None, help="id baseline-эксперимента (необязательно)")
    args = parser.parse_args(argv)

    slug = args.slug.strip()
    if not slug or any(c.isspace() for c in slug):
        raise SystemExit("slug не должен быть пустым или содержать пробелы")
    day = args.date or date.today().strftime("%Y%m%d")
    exp_id = f"E-{day}-{slug}"
    configs_dir = ROOT / "configs"
    target_dir = configs_dir / exp_id
    if target_dir.exists():
        raise SystemExit(f"Эксперимент уже существует: {target_dir}")

    base_line = _resolve_base(args.base, configs_dir, target_dir)
    target_dir.mkdir(parents=True)

    created = f"{day[:4]}-{day[4:6]}-{day[6:8]}"
    tmpl_dir = configs_dir / "_template_"
    readme = (tmpl_dir / "README.md").read_text(encoding="utf-8")
    readme = (
        readme.replace("E-YYYYMMDD-slug", exp_id)
        .replace("H-XXX", args.hypothesis)
        .replace('owner: ""', f'owner: "{args.owner}"')
        .replace("created: YYYY-MM-DD", f"created: {created}")
        .replace("baseline: null", f"baseline: {args.baseline if args.baseline else 'null'}")
    )
    (target_dir / "README.md").write_text(readme, encoding="utf-8")

    config = (tmpl_dir / "config.py").read_text(encoding="utf-8")
    config = (
        config.replace("E-YYYYMMDD-slug", exp_id)
        .replace("H-XXX", args.hypothesis)
        .replace('owner=""', f'owner="{args.owner}"')
    )
    config_lines = config.splitlines()
    base_repr = "[" + ", ".join(f'"{b}"' for b in base_line) + "]"
    for i, line in enumerate(config_lines):
        if line.startswith("_base_ ="):
            config_lines[i] = f"_base_ = {base_repr}"
            break
    (target_dir / "config.py").write_text("\n".join(config_lines) + "\n", encoding="utf-8")

    fm = parse_frontmatter(readme)
    print(f"Создан эксперимент {exp_id}: id={fm.get('id')}, hypothesis={fm.get('hypothesis')}")
    print(f"  {target_dir / 'README.md'}")
    print(f"  {target_dir / 'config.py'}")
    print(f"_base_ = {base_repr}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
