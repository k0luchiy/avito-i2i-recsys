import numpy as np
import pyarrow as pa
import pytest

from add_qrel_features import add_qrel


def test_add_qrel_features_average_rank_ties_and_empty_query():
    table = pa.table(
        {
            "qidx": np.array([0, 0, 0, 2, 2], dtype=np.int32),
            "val": np.array([5.0, 5.0, 1.0, 4.0, 2.0], dtype=np.float32),
        }
    )
    out, new_names = add_qrel(table, ["val"])
    assert new_names == ["qrel_val_rank", "qrel_val_diff"]
    rank = out["qrel_val_rank"].to_numpy(zero_copy_only=False)
    diff = out["qrel_val_diff"].to_numpy(zero_copy_only=False)
    # Запрос 0: [5, 5, 1] -> ties получают средний ранг (1+2)/2 / 3 = 0.5.
    np.testing.assert_allclose(rank[:3], [0.5, 0.5, 1.0], rtol=0, atol=1e-6)
    # Запрос 1 пуст: строк нет, значения не должны захватывать соседний запрос.
    # Запрос 2: [4, 2] -> [0.5, 1.0].
    np.testing.assert_allclose(rank[3:], [0.5, 1.0], rtol=0, atol=1e-6)
    # Diff от среднего по своему запросу.
    np.testing.assert_allclose(
        diff,
        [5 - 11 / 3, 5 - 11 / 3, 1 - 11 / 3, 1.0, -1.0],
        rtol=0,
        atol=1e-5,
    )


def test_add_qrel_features_empty_table():
    table = pa.table(
        {
            "qidx": np.array([], dtype=np.int32),
            "val": np.array([], dtype=np.float32),
        }
    )
    out, new_names = add_qrel(table, ["val"])
    assert out.num_rows == 0
    assert new_names == []


def test_add_qrel_features_missing_column_raises():
    table = pa.table({"qidx": np.array([0], dtype=np.int32)})
    with pytest.raises(ValueError):
        add_qrel(table, ["val"])
