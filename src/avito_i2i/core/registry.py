"""Простые реестры компонентов: источники кандидатов, признаки, ранкеры."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, Optional


class Registry:
    """Именованный реестр классов/функций с декоратором `register`."""

    def __init__(self, name: str):
        self.name = name
        self._items: Dict[str, Any] = {}

    def register(self, name: Optional[str] = None) -> Callable[[Any], Any]:
        def decorator(obj: Any) -> Any:
            key = name or getattr(obj, "__name__", None)
            if not key:
                raise ValueError(f"Не удалось определить имя для регистрации в {self.name}")
            if key in self._items:
                raise ValueError(f"Компонент {key!r} уже зарегистрирован в {self.name}")
            self._items[key] = obj
            return obj

        return decorator

    def get(self, name: str) -> Any:
        try:
            return self._items[name]
        except KeyError as exc:
            raise KeyError(
                f"Компонент {name!r} не найден в {self.name}; доступны: {sorted(self._items)}"
            ) from exc

    def names(self) -> list[str]:
        return sorted(self._items)

    def items(self) -> Iterator[tuple[str, Any]]:
        return iter(self._items.items())

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def __len__(self) -> int:
        return len(self._items)


CANDIDATE_SOURCES = Registry("candidate_sources")
FEATURES = Registry("features")
RANKERS = Registry("rankers")
