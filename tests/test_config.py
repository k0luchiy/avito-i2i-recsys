from pathlib import Path

import pytest

from avito_i2i.core.config import apply_overrides, deep_merge, get_path, load_config, parse_value
from avito_i2i.core.paths import data_dir, data_file, work_dir
from avito_i2i.core.registry import Registry


def test_deep_merge_and_get_path():
    merged = deep_merge({"a": {"b": 1, "c": 2}, "x": 10}, {"a": {"c": 3}, "y": 20})
    assert merged == {"a": {"b": 1, "c": 3}, "x": 10, "y": 20}
    assert get_path(merged, "a.c") == 3
    assert get_path(merged, "a.missing", default="fallback") == "fallback"


def test_parse_value_and_overrides():
    assert parse_value("42") == 42
    assert parse_value("3.5") == 3.5
    assert parse_value("true") is True
    assert parse_value("[1, 2]") == [1, 2]
    assert parse_value("abc") == "abc"
    cfg = apply_overrides({"a": {"b": 1}, "c": [1]}, ["a.b=5", "c=[2, 3]", "new.key=hello"])
    assert cfg == {"a": {"b": 5}, "c": [2, 3], "new": {"key": "hello"}}


def test_load_config_inheritance_and_overrides(tmp_path: Path):
    base = tmp_path / "base.py"
    base.write_text("data = dict(x=1, y=2)\nexperiment = dict(seed=42)\n", encoding="utf-8")
    child = tmp_path / "child.py"
    child.write_text(
        '_base_ = ["base.py"]\ndata = dict(y=20, z=30)\nexperiment = dict(id="E-test")\n',
        encoding="utf-8",
    )
    cfg = load_config(child)
    assert cfg == {
        "data": {"x": 1, "y": 20, "z": 30},
        "experiment": {"seed": 42, "id": "E-test"},
    }
    cfg = load_config(child, overrides=["data.x=100", "experiment.tags=[\"a\"]"])
    assert cfg["data"]["x"] == 100
    assert cfg["experiment"]["tags"] == ["a"]


def test_load_config_cycle_detected(tmp_path: Path):
    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    a.write_text('_base_ = ["b.py"]\nx = 1\n', encoding="utf-8")
    b.write_text('_base_ = ["a.py"]\ny = 2\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(a)


def test_registry():
    reg = Registry("test")

    @reg.register()
    def foo():
        return 1

    @reg.register("bar")
    class Bar:
        pass

    assert "foo" in reg and "bar" in reg
    assert reg.names() == ["bar", "foo"]
    assert reg.get("foo")() == 1
    assert isinstance(reg.get("bar")(), Bar)
    with pytest.raises(KeyError):
        reg.get("missing")
    with pytest.raises(ValueError):
        @reg.register("foo")
        def foo2():
            pass


def test_paths_env(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    assert data_dir() == (tmp_path / "data").resolve()
    assert work_dir() == (tmp_path / "work").resolve()
    assert data_file("catalog.parquet") == (tmp_path / "data" / "catalog.parquet").resolve()
    abs_path = tmp_path / "somewhere" / "x.parquet"
    assert data_file(abs_path) == abs_path.resolve()
