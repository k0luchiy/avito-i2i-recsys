"""Пути проекта: сырые данные, рабочая папка артефактов, запуски экспериментов."""
from __future__ import annotations

import os
from pathlib import Path

# .../AvitoBootcamp_TT/src/avito_i2i/core/paths.py -> .../AvitoBootcamp_TT
REPO_ROOT = Path(__file__).resolve().parents[3]


def data_dir() -> Path:
    """Каталог сырых данных. По умолчанию `<repo>/data`, переопределяется AVITO_DATA_DIR."""
    raw = os.environ.get("AVITO_DATA_DIR")
    return Path(raw).expanduser().resolve() if raw else (REPO_ROOT / "data")


def work_dir() -> Path:
    """Каталог артефактов. По умолчанию `<repo>/artifacts`, переопределяется AVITO_WORK_DIR."""
    raw = os.environ.get("AVITO_WORK_DIR")
    return Path(raw).expanduser().resolve() if raw else (REPO_ROOT / "artifacts")


def data_file(name: str | Path) -> Path:
    """Путь к файлу данных: абсолютный путь используется как есть, относительный — от data_dir()."""
    p = Path(name).expanduser()
    return p.resolve() if p.is_absolute() else (data_dir() / p)


def snapshot_dir(snapshot_id: str, create: bool = False) -> Path:
    p = work_dir() / "snapshots" / snapshot_id
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def run_dir(experiment_id: str, create: bool = False) -> Path:
    p = work_dir() / "runs" / experiment_id
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p
