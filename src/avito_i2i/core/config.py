"""Загрузка Python-конфигов с наследованием (`_base_`) и override'ами (`--set`).

Формат конфига — Python-файл, например:

    _base_ = ["../_base_/data.py", "../_base_/validation.py"]
    experiment = dict(id="E-20261216-foo", hypothesis="H-001", seed=42)

Наследование: сначала загружаются базовые конфиги (в порядке списка) и глубоко
мержатся, затем поверх — переменные текущего файла. `--set a.b=value` меняет
значение по dot-пути после загрузки.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Рекурсивно смержить два словаря; значения из override имеют приоритет."""
    result: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def parse_value(raw: str) -> Any:
    """Разобрать значение из `--set`: JSON/Python-литерал, иначе строка."""
    text = raw.strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return raw


def set_by_path(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    """Установить значение по dot-пути `a.b.c`, создавая промежуточные словари."""
    parts = [p for p in dotted_key.split(".") if p]
    if not parts:
        raise ValueError("Пустой ключ для --set")
    node: dict[str, Any] = config
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            node[part] = nxt
        node = nxt
    node[parts[-1]] = value


def apply_overrides(config: dict[str, Any], overrides: Sequence[str] | Mapping[str, Any] | None) -> dict[str, Any]:
    """Применить override'ы: список строк `key=value`, список `(key, value)` или dict."""
    result = copy.deepcopy(config)
    if not overrides:
        return result
    if isinstance(overrides, Mapping):
        for key, value in overrides.items():
            set_by_path(result, str(key), value)
        return result
    for item in overrides:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            key, raw_value = item
            value = raw_value
        else:
            text = str(item)
            if "=" not in text:
                raise ValueError(f"Ожидалось key=value, получено: {text!r}")
            key, raw_value = text.split("=", 1)
            value = parse_value(str(raw_value))
        set_by_path(result, str(key).strip(), value)
    return result


def _exec_config(path: Path) -> tuple[dict[str, Any], list[Any]]:
    source = path.read_text(encoding="utf-8")
    namespace: dict[str, Any] = {"__file__": str(path), "__name__": "__config__"}
    exec(compile(source, str(path), "exec"), namespace)  # noqa: S102 - доверенные конфиги проекта
    bases = namespace.pop("_base_", [])
    if isinstance(bases, (str, Path)):
        bases = [bases]
    values = {
        k: v
        for k, v in namespace.items()
        if not k.startswith("__") and k != "_base_"
    }
    return values, list(bases)


def _resolve_base(base: Any, config_path: Path) -> Path:
    p = Path(str(base)).expanduser()
    if not p.is_absolute():
        p = (config_path.parent / p).resolve()
    if p.suffix != ".py":
        p = p.with_suffix(".py")
    if not p.exists():
        raise FileNotFoundError(f"Базовый конфиг не найден: {p} (из {config_path})")
    return p


def load_config(
    path: str | Path,
    overrides: Sequence[str] | Mapping[str, Any] | None = None,
    *,
    _seen: set[Path] | None = None,
) -> dict[str, Any]:
    """Загрузить конфиг с учётом `_base_` и применить override'ы."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Конфиг не найден: {config_path}")
    seen = set() if _seen is None else set(_seen)
    if config_path in seen:
        raise ValueError(f"Циклическое наследование конфигов: {config_path}")
    seen.add(config_path)

    values, bases = _exec_config(config_path)
    merged: dict[str, Any] = {}
    for base in bases:
        base_path = _resolve_base(base, config_path)
        base_cfg = load_config(base_path, overrides=None, _seen=seen)
        merged = deep_merge(merged, base_cfg)
    merged = deep_merge(merged, values)
    return apply_overrides(merged, overrides)


def get_path(config: Mapping[str, Any], dotted_key: str, default: Any = None) -> Any:
    """Прочитать значение по dot-пути."""
    node: Any = config
    for part in dotted_key.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node
