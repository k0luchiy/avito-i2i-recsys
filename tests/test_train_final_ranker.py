from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from train_final_ranker import _arrow_fill_features, _arrow_sample_plan, _sample_indices


def test_sample_indices_keeps_positives_and_groups():
    q = np.repeat([0, 0, 1, 1, 2, 2], [4, 4, 2, 2, 4, 4])
    y = np.zeros(len(q), dtype=np.int32)
    y[0] = 1
    y[8] = 1
    # запрос 1 без positive должен быть отброшен
    idx, ys, gs = _sample_indices(q, y, max_neg=1, seed=42)
    assert int(ys.sum()) == 2
    assert len(gs) == 2
    assert int(gs.sum()) == len(idx)
    assert set(ys.tolist()) <= {0, 1}


def test_arrow_fill_features_matches_direct_take(tmp_path: Path):
    rng = np.random.default_rng(0)
    nq = 6
    q = np.repeat(np.arange(nq), 5)
    rel = np.zeros(len(q), dtype=np.int32)
    rel[np.arange(nq) * 5] = 1
    table = pa.table(
        {
            "qidx": q,
            "rel": rel,
            "f1": rng.normal(size=len(q)),
            "f2": rng.normal(size=len(q)),
            "f3": rng.normal(size=len(q)),
        }
    )
    path = tmp_path / "cache.parquet"
    pq.write_table(table, path, row_group_size=3)
    cols = ["f1", "f2", "f3"]
    idx, y, _ = _arrow_sample_plan(path, max_neg=3, seed=42)
    X = np.empty((len(idx), 3), dtype=np.float32)
    _arrow_fill_features(path, cols, idx, X, 0, batch_size=4)
    ref = np.column_stack(
        [table[c].to_numpy()[idx].astype(np.float32) for c in cols]
    )
    assert np.array_equal(X, ref)
    assert len(y) == len(idx)
