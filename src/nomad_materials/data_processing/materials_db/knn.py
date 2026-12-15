"""
k-nearest neighbours over the representative MBTR rows.

Same maths as the M2 "sdtn" path in knn_sampled_bench.py:
  1. sparse top-n of dot products, n = k + 1 + oversample
     (sparse_dot_topn.sp_matmul_topn if installed, scipy otherwise);
  2. exact Euclidean re-ranking  d2 = |q|^2 + |c|^2 - 2 q.c,  self excluded;
  3. k smallest d2 per query.
Only candidates with a non-zero dot product are ever considered, so a material
whose elements share nothing with the rest of the pool gets a short (or empty)
list, as before.

Ties are broken by pool position (= sorted material_id), so every run gives
the same lists for the same data. ``knn_blocked`` gives the same lists with
the pool cut into blocks of candidates (neighbours.py).

Pre-selection by dot product equals selection by distance only when all rows
have the same norm. That holds for this descriptor: k2 and k3 are each
l2-normalised, so every row has |x|^2 = 2. Should that ever change, raise
``oversample``.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

EMPTY = ""   # padding value in the neighbour-id arrays


# --------------------------------------------------------------------------- #
# sparse top-n
# --------------------------------------------------------------------------- #
def _topn_scipy(Q: sp.csr_matrix, XT: sp.csr_matrix, ntop: int) -> sp.csr_matrix:
    S = (Q @ XT).tocsr()
    S.eliminate_zeros()
    nq = S.shape[0]
    r = np.repeat(np.arange(nq), np.diff(S.indptr))
    keep = _first_k_per_row(r, -S.data.astype(np.float64), S.indices, ntop)
    r, c, v = r[keep], S.indices[keep], S.data[keep]
    return sp.csr_matrix((v, (r, c)), shape=S.shape)


def topn_dot(Q, XT, ntop: int, threads: int = 1) -> sp.csr_matrix:
    """(nq x N) CSR holding, per row of Q, the ntop largest non-zero dot
    products with the columns of XT."""
    try:
        from sparse_dot_topn import sp_matmul_topn
    except ImportError:
        return _topn_scipy(Q, XT, ntop)
    return sp.csr_matrix(sp_matmul_topn(Q, XT, top_n=ntop, n_threads=threads))


def _first_k_per_row(rows, key, tiebreak, k):
    """Boolean mask selecting, per row, the k entries with the smallest key
    (ties: smallest tiebreak). rows need not be sorted."""
    if len(rows) == 0:
        return np.zeros(0, dtype=bool)
    order = np.lexsort((tiebreak, key, rows))
    r = rows[order]
    start = np.r_[0, np.flatnonzero(np.diff(r)) + 1]
    rank = np.arange(len(r)) - np.repeat(start, np.diff(np.r_[start, len(r)]))
    mask = np.zeros(len(rows), dtype=bool)
    mask[order[rank < k]] = True
    return mask


# --------------------------------------------------------------------------- #
@dataclass
class Neighbours:
    """Neighbour lists for ``ids`` (all arrays have len(ids) rows).

    nbr   (n, k) str   neighbour material ids, EMPTY when the list is short
    d2    (n, k) f64   squared Euclidean distance, inf when EMPTY
    cos   (n, k) f64   cosine similarity, nan when EMPTY
    """
    ids: np.ndarray
    nbr: np.ndarray
    d2: np.ndarray
    cos: np.ndarray

    @property
    def k(self) -> int:
        return self.nbr.shape[1]

    def save(self, path) -> None:
        np.savez(path, ids=self.ids.astype(str), nbr=self.nbr.astype(str),
                 d2=self.d2, cos=self.cos)

    @classmethod
    def load(cls, path) -> Neighbours:
        z = np.load(path, allow_pickle=False)
        return cls(z["ids"], z["nbr"], z["d2"], z["cos"])


def _cat(parts: list, dtype) -> np.ndarray:
    """np.concatenate(parts), or an empty array of ``dtype``."""
    return np.concatenate(parts) if parts else np.zeros(0, dtype)


def _drop_empty_columns(X: sp.csr_matrix) -> sp.csr_matrix:
    """X restricted to the columns that hold a value in some row.

    The MBTR layout over all 118 elements is ~76 M columns wide, nearly all
    of them empty for any real pool; X.T would carry an index pointer per
    column. Dot products are unchanged, and the remapping keeps the column
    order, so every sum is accumulated in the same order as before."""
    cols, inv = np.unique(X.indices, return_inverse=True)
    if len(cols) == X.shape[1]:
        return X
    return sp.csr_matrix((X.data, inv.astype(X.indices.dtype), X.indptr),
                         shape=(X.shape[0], len(cols)))


class Pool:
    """The feature matrix in a fixed row order plus what the kNN needs from
    it. Rows must be sorted by material id (FeatureStore.load_matrix does).
    Columns that are empty in every row are dropped (_drop_empty_columns)."""

    def __init__(self, X: sp.csr_matrix, ids: Iterable[str], dtype=np.float64):
        self.ids = np.asarray(list(ids), dtype=str)
        if len(self.ids) != X.shape[0]:
            raise ValueError("one id per row")
        if len(self.ids) > 1 and not np.all(self.ids[:-1] < self.ids[1:]):
            raise ValueError("pool ids must be unique and sorted")
        self.X = _drop_empty_columns(X.astype(dtype).tocsr())
        self.X.sort_indices()
        sq = self.X.multiply(self.X).sum(axis=1)
        self.sq = np.asarray(sq).ravel().astype(np.float64)
        self._XT = None

    @property
    def XT(self):
        if self._XT is None:
            self._XT = self.X.T.tocsr()
        return self._XT

    def positions(self, mids: Iterable[str]) -> np.ndarray:
        mids = np.asarray(list(mids), dtype=str)
        pos = np.searchsorted(self.ids, mids)
        last = len(self.ids) - 1
        ok = (pos < len(self.ids)) & (self.ids[np.minimum(pos, last)] == mids)
        if not ok.all():
            raise KeyError(f"not in pool: {mids[~ok][:5].tolist()}")
        return pos


def _assemble(pool: Pool, qpos, r, c, d2, dot, k) -> Neighbours:
    """Pick the k smallest d2 per query (tie: pool position) and format."""
    nq = len(qpos)
    keep = _first_k_per_row(r, d2, c, k)
    r, c, d2, dot = r[keep], c[keep], d2[keep], dot[keep]
    order = np.lexsort((c, d2, r))
    r, c, d2, dot = r[order], c[order], d2[order], dot[order]
    slot = np.arange(len(r)) - np.searchsorted(r, r)   # rank within row
    nbr = np.full((nq, k), EMPTY, dtype=pool.ids.dtype)
    D2 = np.full((nq, k), np.inf)
    COS = np.full((nq, k), np.nan)
    nbr[r, slot] = pool.ids[c]
    D2[r, slot] = d2
    COS[r, slot] = dot / np.sqrt(pool.sq[qpos[r]] * pool.sq[c])
    return Neighbours(pool.ids[qpos], nbr, D2, COS)


def knn_query(pool: Pool, qpos: np.ndarray, k: int, *, oversample: int = 0,
              threads: int = 1, chunk: int = 10_000) -> Neighbours:
    """Neighbour lists of pool rows ``qpos`` against the whole pool."""
    qpos = np.asarray(qpos, dtype=np.int64)
    ntop = k + 1 + oversample
    R, C, D2, DOT = [], [], [], []
    for s in range(0, len(qpos), chunk):
        ids = qpos[s:s + chunk]
        S = topn_dot(pool.X[ids], pool.XT, ntop, threads)
        r = np.repeat(np.arange(S.shape[0]), np.diff(S.indptr)) + s
        c = S.indices.astype(np.int64)
        dot = S.data.astype(np.float64)
        keep = c != qpos[r]                       # self excluded
        r, c, dot = r[keep], c[keep], dot[keep]
        d2 = np.maximum(pool.sq[qpos[r]] + pool.sq[c] - 2.0 * dot, 0.0)
        R.append(r), C.append(c), D2.append(d2), DOT.append(dot)
    return _assemble(pool, qpos, _cat(R, np.int64), _cat(C, np.int64),
                     _cat(D2, float), _cat(DOT, float), k)


def knn_all(pool: Pool, k: int, **kw) -> Neighbours:
    return knn_query(pool, np.arange(len(pool.ids)), k, **kw)


# --------------------------------------------------------------------------- #
# blocked kNN: the production path
# --------------------------------------------------------------------------- #
# Memory model of one block (bytes per non-zero value): while the inverted
# index is built, the block's rows (CSR: 4 B value + 4 B column), the
# column-compacted copy and the index (CSR of the transpose) coexist.
BYTES_PER_BLOCK_NNZ = 24
# without sparse_dot_topn, scipy builds the complete product matrix of a
# query batch: fine for tests, not for production pools
SCIPY_MAX_POOL = 100_000


class SparseDotTopnMissing(RuntimeError):
    pass


def has_sparse_dot_topn() -> bool:
    try:
        import sparse_dot_topn  # noqa: F401
    except ImportError:
        return False
    return True


class BlockIndex:
    """Inverted index of one block of candidates: for every column that is
    non-zero in the block, the candidates that have it (CSR of the
    transpose), in float32. The block's rows are not kept.

    ``ids`` must be sorted (FeatureStore.plan_blocks delivers them so).
    Columns that are empty in the whole block are dropped; queries are
    restricted to the block's columns (``restrict``), which leaves every dot
    product unchanged."""

    def __init__(self, X: sp.csr_matrix, ids: Iterable[str]):
        self.ids = np.asarray(list(ids), dtype=str)
        if len(self.ids) != X.shape[0]:
            raise ValueError("one id per row")
        if len(self.ids) > 1 and not np.all(self.ids[:-1] < self.ids[1:]):
            raise ValueError("block ids must be unique and sorted")
        X = X.tocsr().astype(np.float32)
        X.sum_duplicates()
        self.n_features = X.shape[1]
        self.sq = np.asarray(X.multiply(X).sum(axis=1), dtype=np.float64).ravel()
        self.cols, inv = np.unique(X.indices, return_inverse=True)
        Xc = sp.csr_matrix((X.data, inv.astype(np.int32), X.indptr),
                           shape=(X.shape[0], len(self.cols)))
        del X
        self.XT = Xc.T.tocsr()
        del Xc
        self.XT.sort_indices()

    @property
    def nnz(self) -> int:
        return int(self.XT.nnz)

    def restrict(self, Q: sp.csr_matrix) -> sp.csr_matrix:
        """Query rows (global columns) -> the block's column space."""
        Q = Q.tocsr()
        pos = np.searchsorted(self.cols, Q.indices)
        pos_c = np.minimum(pos, max(len(self.cols) - 1, 0))
        keep = (pos < len(self.cols)) & (self.cols[pos_c] == Q.indices) \
            if len(self.cols) else np.zeros(len(Q.indices), dtype=bool)
        row_of = np.repeat(np.arange(Q.shape[0]), np.diff(Q.indptr))
        indptr = np.r_[0, np.cumsum(np.bincount(row_of[keep], minlength=Q.shape[0]))]
        return sp.csr_matrix((Q.data[keep].astype(np.float32),
                              pos[keep].astype(np.int32), indptr),
                             shape=(Q.shape[0], len(self.cols)))


def _top_k(qids, r, cand, d2, dot, sq_q, sq_c, k) -> Neighbours:
    """k smallest d2 per query row r (ties: smaller candidate id)."""
    nq = len(qids)
    nbr = np.full((nq, k), EMPTY, dtype=qids.dtype if len(qids) else "<U1")
    D2 = np.full((nq, k), np.inf)
    COS = np.full((nq, k), np.nan)
    if len(r):
        order = np.lexsort((cand, d2, r))
        r, cand, d2, dot, sq_q, sq_c = (
            a[order] for a in (r, cand, d2, dot, sq_q, sq_c))
        start = np.searchsorted(r, r)
        slot = np.arange(len(r)) - start
        keep = slot < k
        r, cand, d2, dot, sq_q, sq_c, slot = (
            a[keep] for a in (r, cand, d2, dot, sq_q, sq_c, slot))
        nbr = nbr.astype(np.result_type(nbr.dtype, cand.dtype))
        nbr[r, slot] = cand
        D2[r, slot] = d2
        COS[r, slot] = dot / np.sqrt(sq_q * sq_c)
    return Neighbours(np.asarray(qids), nbr, D2, COS)


def knn_against_block(index: BlockIndex, queries, qids, k: int, *,
                      oversample: int = 0, threads: int = 1,
                      query_batch: int = 10_000) -> Neighbours:
    """The k nearest candidates of ``index`` for every query in ``qids``.
    ``queries``: CSR rows of the queries (global columns, in ``qids``
    order), or a function ids -> such rows, called per batch of
    ``query_batch`` queries (only one batch is in memory at a time). A query
    that is itself in the block is not its own neighbour. Pre-selection by
    dot product (ntop = k + 1 + oversample) equals selection by distance
    because every row has the same norm (module docstring); candidates with
    exactly equal dot products at the cut can make that selection depend on
    the blocking, oversample > 0 widens the margin."""
    qids = np.asarray(list(qids), dtype=str)
    ntop = k + 1 + oversample
    R, C, DOT, SQ = [], [], [], []
    for s in range(0, len(qids), query_batch):
        if callable(queries):
            Qb = queries(qids[s:s + query_batch]).tocsr()
        else:
            Qb = queries[s:s + query_batch].tocsr()
        SQ.append(np.asarray(Qb.multiply(Qb).sum(axis=1), dtype=np.float64).ravel())
        S = topn_dot(index.restrict(Qb), index.XT, ntop, threads)
        del Qb
        r = np.repeat(np.arange(S.shape[0]), np.diff(S.indptr)) + s
        R.append(r)
        C.append(S.indices.astype(np.int64))
        DOT.append(S.data.astype(np.float64))
    sq_q_all = np.concatenate(SQ) if SQ else np.zeros(0)
    r, c, dot = _cat(R, np.int64), _cat(C, np.int64), _cat(DOT, float)
    cand = index.ids[c] if len(c) else np.zeros(0, dtype=index.ids.dtype)
    keep = cand != qids[r]                      # self excluded
    r, c, cand, dot = r[keep], c[keep], cand[keep], dot[keep]
    sq_q, sq_c = sq_q_all[r], index.sq[c]
    d2 = np.maximum(sq_q + sq_c - 2.0 * dot, 0.0)
    return _top_k(qids, r, cand, d2, dot, sq_q, sq_c, k)


def merge_neighbours(parts: list[Neighbours], k: int) -> Neighbours:
    """Global k nearest from per-block results for the SAME queries in the
    same order. Exact: the k nearest overall are among the k nearest of the
    blocks. Ties are broken by candidate id, as within a block."""
    if not parts:
        raise ValueError("nothing to merge")
    qids = parts[0].ids
    for p in parts[1:]:
        if not np.array_equal(p.ids, qids):
            raise ValueError("parts must be for the same queries in the same order")
    rows, cand, d2, cos = [], [], [], []
    for p in parts:
        valid = p.nbr != EMPTY
        rr = np.nonzero(valid)[0]
        rows.append(rr)
        cand.append(p.nbr[valid])
        d2.append(p.d2[valid])
        cos.append(p.cos[valid])
    r = np.concatenate(rows)
    c = np.concatenate(cand) if cand else np.zeros(0, dtype=str)
    D2, COS = np.concatenate(d2), np.concatenate(cos)
    # _top_k computes cos from dot and norms; pass cos through as dot with
    # unit norms so stored values stay bit-identical
    ones = np.ones(len(r))
    return _top_k(qids, r, c, D2, COS, ones, ones, k)


def require_topn_backend(n_pool: int):
    if n_pool > SCIPY_MAX_POOL and not has_sparse_dot_topn():
        raise SparseDotTopnMissing(
            f"kNN over {n_pool} materials needs sparse_dot_topn (pip install "
            "sparse-dot-topn); the scipy fallback builds the full product matrix")


def knn_blocked(blocks: Iterable[tuple[np.ndarray, sp.csr_matrix]],
                query_ids, load_queries, k: int, *, oversample: int = 0,
                threads: int = 1, query_batch: int = 10_000,
                on_block=None) -> Neighbours:
    """Exact kNN of ``query_ids`` against all candidates, one block at a time.

    blocks        iterable of (sorted candidate ids, their rows): the pool,
                  cut into blocks (one block = everything at once)
    load_queries  ids -> CSR rows in global columns (the queries' MBTRs);
                  called per batch of ``query_batch`` queries, so only one
                  batch is in memory next to a block
    on_block      optional callback(i, BlockIndex, Neighbours) per block
                  (timing, writing partial results for a distributed run)

    The result does not depend on how the pool is cut into blocks (up to
    exact ties at the pre-selection cut, see knn_against_block)."""
    qids = np.asarray(sorted(set(query_ids)), dtype=str)
    parts = []
    for i, (ids, X) in enumerate(blocks):
        index = BlockIndex(X, ids)
        del X
        part = knn_against_block(index, load_queries, qids, k,
                                 oversample=oversample, threads=threads,
                                 query_batch=query_batch)
        if on_block is not None:
            on_block(i, index, part)
        parts.append(part)
        del index
    if not parts:
        return _top_k(qids, np.zeros(0, np.int64), np.zeros(0, str), np.zeros(0),
                      np.zeros(0), np.zeros(0), np.zeros(0), k)
    return parts[0] if len(parts) == 1 else merge_neighbours(parts, k)
