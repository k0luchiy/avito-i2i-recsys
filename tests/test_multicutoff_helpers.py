from pathlib import Path

import numpy as np

from cluster_eval_lib import Pool
from cluster_multicutoff_oof import _sample_extra_pool
from combine_extra_rankings import main as combine_main


def test_sample_extra_pool_keeps_positives_and_drops_empty_queries():
    qidx = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int64)
    rel = np.array([1, 0, 0, 0, 0, 0, 0], dtype=np.int32)
    X = np.arange(len(qidx), dtype=np.float32).reshape(-1, 1)
    pool = Pool(qidx, np.zeros_like(qidx), np.zeros_like(qidx), rel, X, ["f"])
    Xs, ys, gs = _sample_extra_pool(pool, max_neg=2, seed=42)
    # запрос 1 без positive должен исчезнуть; positive запроса 0 сохранён.
    assert len(ys) == len(gs) or gs.sum() == len(ys)
    assert int(gs.sum()) == len(ys)
    assert len(gs) == 1
    assert ys[0] == 1
    assert Xs.shape[1] == 1


def test_combine_extra_rankings(tmp_path: Path):
    p1 = tmp_path / "p.npz"
    p2 = tmp_path / "s.npz"
    np.savez_compressed(
        p1,
        request_ids=np.asarray(["r1", "r2"], dtype=object),
        items=np.array([[1, 2, -1], [3, 4, -1]], dtype=np.int32),
    )
    np.savez_compressed(
        p2,
        request_ids=np.asarray(["r1", "r2"], dtype=object),
        items=np.array([[2, 5, -1], [6, 7, -1]], dtype=np.int32),
    )
    out = tmp_path / "out.npz"
    rc = combine_main(
        [
            "--primary", str(p1),
            "--secondary", str(p2),
            "--top-primary", "2",
            "--top-secondary", "2",
            "--out", str(out),
        ]
    )
    assert rc == 0
    z = np.load(out, allow_pickle=True)
    assert z["items"].shape == (2, 4)
    assert z["items"][0].tolist() == [1, 2, 5, -1]
    assert z["items"][1].tolist() == [3, 4, 6, 7]
