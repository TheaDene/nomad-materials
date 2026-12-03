"""Pool drops columns that are empty in every row (MBTR over 118 elements is
~76 M columns wide); the neighbour lists must not change."""
import numpy as np
import scipy.sparse as sp

from nomad_materials.data_processing.materials_db import knn as K


def _random_pool(n=40, width=200_000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        # a few dense-ish blocks per row, like the k2/k3 terms of a few species
        cols = np.unique(np.concatenate([b + np.arange(30) for b in
                                         rng.choice(width - 30, 3, replace=False)]))
        vals = rng.random(len(cols)).astype(np.float32)
        rows.append(sp.csr_matrix((vals / np.linalg.norm(vals),
                                   (np.zeros(len(cols), int), cols)), shape=(1, width)))
    return sp.vstack(rows, format="csr"), [f"m{i:03d}" for i in range(n)]


def test_empty_columns_are_dropped_and_neighbours_unchanged(monkeypatch):
    X, ids = _random_pool()
    pool = K.Pool(X, ids)
    assert pool.X.shape == (X.shape[0], len(np.unique(X.indices)))
    got = K.knn_all(pool, 5)

    monkeypatch.setattr(K, "_drop_empty_columns", lambda X: X)
    full = K.Pool(X, ids)
    assert full.X.shape == X.shape
    want = K.knn_all(full, 5)

    assert np.array_equal(got.nbr, want.nbr)
    assert np.array_equal(got.d2, want.d2)
    assert np.array_equal(got.cos, want.cos, equal_nan=True)


def test_query_subset_equals_rows_of_the_full_run():
    """What the pipeline does: only this file's materials are queried, but
    against the whole pool."""
    X, ids = _random_pool(seed=1)
    pool = K.Pool(X, ids)
    every = K.knn_all(pool, 4)
    some = ["m003", "m017", "m031"]
    part = K.knn_query(pool, pool.positions(some), 4)
    rows = [ids.index(m) for m in some]
    assert part.ids.tolist() == some
    assert np.array_equal(part.nbr, every.nbr[rows])
    assert np.array_equal(part.cos, every.cos[rows], equal_nan=True)


# --------------------------------------------------------------------------- #
# blocked kNN (production path)
# --------------------------------------------------------------------------- #
import pytest  # noqa: E402


def _blocks(X, ids, n_blocks):
    cuts = np.linspace(0, len(ids), n_blocks + 1).astype(int)
    return [(np.asarray(ids[a:b]), X[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]


def _loader(X, ids):
    pos = {m: i for i, m in enumerate(ids)}
    return lambda q: X[[pos[m] for m in q]]


@pytest.mark.parametrize("n_blocks", [1, 2, 7])
def test_blocked_equals_the_reference(n_blocks):
    X, ids = _random_pool(n=300, seed=3)
    ref = K.knn_all(K.Pool(X, ids), 5)
    got = K.knn_blocked(_blocks(X, ids, n_blocks), ids, _loader(X, ids), 5,
                        query_batch=37)
    assert got.ids.tolist() == ids
    assert np.array_equal(got.nbr, ref.nbr)
    np.testing.assert_allclose(got.cos, ref.cos, rtol=0, atol=2e-6)
    np.testing.assert_allclose(got.d2, ref.d2, rtol=0, atol=5e-6)


def test_result_does_not_depend_on_the_blocking():
    X, ids = _random_pool(n=300, seed=4)
    runs = [K.knn_blocked(_blocks(X, ids, n), ids, _loader(X, ids), 6,
                          query_batch=q)
            for n, q in ((1, 10_000), (2, 50), (7, 13), (300, 1))]
    for other in runs[1:]:
        assert np.array_equal(other.nbr, runs[0].nbr)
        assert np.array_equal(other.d2, runs[0].d2)          # bit-identical
        assert np.array_equal(other.cos, runs[0].cos, equal_nan=True)


def test_ties_are_broken_by_material_id_in_every_blocking():
    # m0 is the query; m1..m6 are exact copies of each other: all at the same
    # distance, so the 3 nearest are the 3 smallest ids, in every blocking
    base = np.zeros((1, 50), np.float32)
    base[0, :10] = 1
    other = np.zeros((1, 50), np.float32)
    other[0, 5:15] = 1
    rows = [base] + [other] * 6
    X = sp.csr_matrix(np.vstack(rows) / np.sqrt(10))
    ids = [f"m{i}" for i in range(7)]
    for n in (1, 2, 3, 7):
        got = K.knn_blocked(_blocks(X, ids, n), ["m0"], _loader(X, ids), 3,
                            oversample=6)
        assert got.nbr[0].tolist() == ["m1", "m2", "m3"], n


def test_queries_outside_the_pool_and_short_lists():
    X, ids = _random_pool(n=50, seed=5)
    # a query with no column in common with anything: empty list
    lonely = sp.csr_matrix(([1.0], ([0], [199_999])), shape=(1, X.shape[1]))
    rows = sp.vstack([X, lonely]).tocsr()
    all_ids = ids + ["zz"]
    got = K.knn_blocked(_blocks(X, ids, 3), ["zz", ids[0]], _loader(rows, all_ids), 4)
    assert got.ids.tolist() == [ids[0], "zz"]
    assert (got.nbr[1] == K.EMPTY).all() and np.isinf(got.d2[1]).all()
    assert ids[0] not in got.nbr[0].tolist()                  # never itself


def test_block_index_keeps_only_the_inverted_index_in_float32():
    X, ids = _random_pool(n=40, seed=6)
    index = K.BlockIndex(X, ids)
    assert index.XT.dtype == np.float32
    assert index.XT.shape == (len(np.unique(X.indices)), 40)
    assert not hasattr(index, "X")


def test_large_pools_need_sparse_dot_topn(monkeypatch):
    monkeypatch.setattr(K, "has_sparse_dot_topn", lambda: False)
    K.require_topn_backend(K.SCIPY_MAX_POOL)                    # fine
    with pytest.raises(K.SparseDotTopnMissing):
        K.require_topn_backend(K.SCIPY_MAX_POOL + 1)
