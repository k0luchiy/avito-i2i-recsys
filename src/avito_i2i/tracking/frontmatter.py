"""Чтение/запись простого YAML-подобного frontmatter в README экспериментов."""
from __future__ import annotations

import ast
import re
from typing import Any

_DELIM = "---"


def split_frontmatter(text: str) -> tuple[str, str]:
    """Вернуть (frontmatter_text, body) или ("", весь текст), если frontmatter нет."""
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != _DELIM:
        return "", text
    for i in range(1, len(lines)):
        if lines[i].strip() == _DELIM:
            return "".join(lines[1:i]), "".join(lines[i + 1 :])
    raise ValueError("Не найден закрывающий разделитель frontmatter `---`")


def _strip_inline_comment(raw: str) -> str:
    """Убрать `# comment` только вне кавычек (кавычки внутри значения не трогаем)."""
    text = raw.strip()
    quote: str | None = None
    i = 0
    while i < len(text):
        ch = text[i]
        if quote is not None:
            if ch == "\\" and quote == '"' and i + 1 < len(text):
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in ('"', "'"):
            quote = ch
        elif ch == "#" and (i == 0 or text[i - 1].isspace()):
            return text[:i].strip()
        i += 1
    return text.strip()


def _parse_scalar(raw: str) -> Any:
    text = _strip_inline_comment(raw)
    if text in ("", "null", "~", "None"):
        return None
    if text in ("true", "True"):
        return True
    if text in ("false", "False"):
        return False
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        quote = text[0]
        inner = text[1:-1]
        if quote == '"':
            inner = inner.replace('\\"', '"')
        return inner
    if text.startswith(("[", "{")):
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def parse_frontmatter(text: str) -> dict[str, Any]:
    """Распарсить frontmatter README в словарь."""
    fm_text, _ = split_frontmatter(text)
    result: dict[str, Any] = {}
    if not fm_text:
        return result
    for line in fm_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, raw = stripped.split(":", 1)
        result[key.strip()] = _parse_scalar(raw)
    return result


def _dump_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, dict)):
        return repr(value)
    text = str(value)
    if text == "" or any(ch in text for ch in [":", "#", "\n", '"']):
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return text


def dump_frontmatter(data: dict[str, Any]) -> str:
    lines = [_DELIM]
    for key, value in data.items():
        lines.append(f"{key}: {_dump_scalar(value)}")
    lines.append(_DELIM)
    return "\n".join(lines) + "\n"


def update_frontmatter(text: str, updates: dict[str, Any]) -> str:
    """Обновить/добавить поля frontmatter, сохранив тело документа."""
    fm_text, body = split_frontmatter(text)
    data = parse_frontmatter(text)
    data.update(updates)
    return dump_frontmatter(data) + body


def replace_results_block(text: str, new_block: str) -> str:
    """Заменить содержимое между <!-- results:start --> и <!-- results:end -->."""
    pattern = re.compile(
        r"(<!-- results:start -->)(.*?)(<!-- results:end -->)", flags=re.DOTALL
    )
    if not pattern.search(text):
        raise ValueError("Не найдены маркеры results:start/results:end")
    return pattern.sub(lambda m: f"{m.group(1)}\n{new_block.strip()}\n{m.group(3)}", text)
