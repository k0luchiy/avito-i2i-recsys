from pathlib import Path

import polars as pl

import validate_answer as va_tool


def _make_dataset(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    catalog = pl.DataFrame(
        {
            "item_id": [1, 2, 3, 4, 5, 6],
            "microcat_id": [10, 10, 10, 20, 10, 10],
            "location_id": [100, 100, 100, 100, 100, 100],
            "region_id": [7, 7, 7, 7, 8, None],
        }
    )
    requests = pl.DataFrame(
        {
            "request_id": ["r_u1_1", "r_u1_3"],
            "user_id": [1001, 1001],
            "anchor_item_id": [1, 3],
            "anchor_view_offset_us": [-10, -20],
        }
    )
    history = pl.DataFrame(
        {
            "user_id": [1001, 1001, 1002],
            "item_id": [1, 2, 2],
            "event_type": ["view", "first_text_message", "view"],
            "event_time_offset_us": [-30, -25, -30],
            "microcat_id": [10, 10, 10],
            "location_id": [100, 100, 100],
            "region_id": [7, 7, 7],
        }
    )
    catalog.write_parquet(data_dir / "catalog.parquet")
    requests.write_parquet(data_dir / "requests.parquet")
    history.write_parquet(data_dir / "history.parquet")
    return data_dir


def test_validate_answer_ok_and_errors(tmp_path: Path):
    data_dir = _make_dataset(tmp_path)
    answer = tmp_path / "answer.csv"
    # Для r_u1_1 валиден item 3 (та же microcat/region, не anchor, не messaged);
    # item 2 messaged -> невалиден; item 4 другая microcat; item 5 другой регион.
    answer.write_text("request_id,item_ids\nr_u1_1,3\nr_u1_3,1\n", encoding="utf-8")
    n_err, errors = va_tool.validate(
        answer,
        data_dir / "requests.parquet",
        data_dir_override=str(data_dir),
        skip_messaged_check=True,
    )
    assert n_err == 0, errors

    bad = tmp_path / "bad.csv"
    bad.write_text(
        "request_id,item_ids\n"
        "r_u1_1,1 2 4 5 3 3\n"  # anchor, messaged, другая microcat, другой регион, дубль
        "r_unknown_999,3\n",
        encoding="utf-8",
    )
    n_err, errors = va_tool.validate(
        bad,
        data_dir / "requests.parquet",
        data_dir_override=str(data_dir),
        skip_messaged_check=False,
    )
    assert n_err > 0
    joined = " ".join(errors)
    assert "anchor_item_id" in joined
    assert "microcat_id" in joined
    assert "region_id" in joined
    assert "дубли" in joined
    assert "Лишние request_id" in joined or "Нет строк" in joined


def test_validate_answer_null_region_is_violation(tmp_path: Path):
    data_dir = _make_dataset(tmp_path)
    # item 6 есть в каталоге и той же microcat, но region_id = null:
    # это должно считаться нарушением, а не пропускаться как null != anchor.
    answer = tmp_path / "answer_null_region.csv"
    answer.write_text(
        "request_id,item_ids\nr_u1_1,6\nr_u1_3,1\n",
        encoding="utf-8",
    )
    n_err, errors = va_tool.validate(
        answer,
        data_dir / "requests.parquet",
        data_dir_override=str(data_dir),
        skip_messaged_check=True,
    )
    assert n_err >= 1
    assert any("region_id" in e for e in errors)


def test_evaluate_check_constraints_null_region_and_missing_item():
    import evaluate as eval_tool

    catalog = pl.DataFrame(
        {
            "item_id": [1, 2, 3],
            "microcat_id": [10, 10, 10],
            "region_id": [7, 7, None],
            "location_id": [100, 100, 100],
        }
    )
    req = pl.DataFrame(
        {
            "request_id": ["q1"],
            "user_id": [1],
            "anchor_item_id": [1],
            "anchor_microcat_id": [10],
            "anchor_region_id": [7],
            "anchor_location_id": [100],
        }
    )
    res = eval_tool._check_constraints(
        req,
        {"q1": [3, 999]},
        catalog,
        messaged_by_user={},
    )
    assert res["group_mismatch"] == 1  # null region у item 3
    assert res["missing_catalog"] == 1  # item 999 отсутствует
    assert res["violations"] >= 2


def test_validate_answer_format_errors(tmp_path: Path):
    data_dir = _make_dataset(tmp_path)
    answer = tmp_path / "bad_format.csv"
    answer.write_text("wrong,header\nr_u1_1,3\n", encoding="utf-8")
    n_err, errors = va_tool.validate(
        answer, data_dir / "requests.parquet", data_dir_override=str(data_dir)
    )
    assert n_err >= 1
    assert any("заголовок" in e.lower() for e in errors)
