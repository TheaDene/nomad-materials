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

Two additions for production:
  * ties are broken by pool position (= sorted material_id), so every run
    gives the same lists for the same data;
  * ``knn_update`` refreshes existing lists after materials were added,
    changed or removed, touching only what can have changed. It returns the
    same lists as a full recompute (see tests/test_similarity.py).

Pre-selection by dot product equals selection by distance only when all rows
have the same norm. That holds for this descriptor: k2 and k3 are each
l2-normalised, so every row has |x|^2 = 2. Should that ever change, raise
``oversample``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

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

    def as_dict(self) -> dict[str, list[tuple[str, float, float]]]:
        out = {}
        for i, m in enumerate(self.ids):
            out[str(m)] = [(str(self.nbr[i, j]), float(self.d2[i, j]), float(self.cos[i, j]))
                           for j in range(self.k) if self.nbr[i, j] != EMPTY]
        return out

    def save(self, path) -> None:
        np.savez(path, ids=self.ids.astype(str), nbr=self.nbr.astype(str),
                 d2=self.d2, cos=self.cos)

    @classmethod
    def load(cls, path) -> "Neighbours":
        z = np.load(path, allow_pickle=False)
        return cls(z["ids"], z["nbr"], z["d2"], z["cos"])


class Pool:
    """The feature matrix in a fixed row order plus what the kNN needs from
    it. Rows must be sorted by material id (FeatureStore.load_matrix does)."""

    def __init__(self, X: sp.csr_matrix, ids: Iterable[str], dtype=np.float64):
        self.ids = np.asarray(list(ids), dtype=str)
        if len(self.ids) != X.shape[0]:
            raise ValueError("one id per row")
        if len(self.ids) > 1 and not np.all(self.ids[:-1] < self.ids[1:]):
            raise ValueError("pool ids must be unique and sorted")
        self.X = X.astype(dtype).tocsr()
        self.X.sort_indices()
        self.sq = np.asarray(self.X.multiply(self.X).sum(axis=1)).ravel().astype(np.float64)
        self._XT = None

    @property
    def XT(self):
        if self._XT is None:
            self._XT = self.X.T.tocsr()
        return self._XT

    def positions(self, mids: Iterable[str]) -> np.ndarray:
        mids = np.asarray(list(mids), dtype=str)
        pos = np.searchsorted(self.ids, mids)
        ok = (pos < len(self.ids)) & (self.ids[np.minimum(pos, len(self.ids) - 1)] == mids)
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
    cat = (lambda a, t: np.concatenate(a) if a else np.zeros(0, t))
    return _assemble(pool, qpos, cat(R, np.int64), cat(C, np.int64),
                     cat(D2, float), cat(DOT, float), k)


def knn_all(pool: Pool, k: int, **kw) -> Neighbours:
    return knn_query(pool, np.arange(len(pool.ids)), k, **kw)


# --------------------------------------------------------------------------- #
# incremental update
# --------------------------------------------------------------------------- #
def knn_update(pool: Pool, prev: Optional[Neighbours], dirty: Iterable[str],
               removed: Iterable[str], k: int, *, oversample: int = 0,
               threads: int = 1, chunk: int = 10_000):
    """Neighbour lists for the current pool, reusing ``prev`` where possible.

    pool     current pool (all live materials, new vectors included)
    prev     lists from the previous run (None -> full recompute)
    dirty    material ids that are new or whose vector changed
    removed  material ids no longer in the pool

    A material j that is neither dirty nor removed keeps its old list unless
      (a) one of its old neighbours is dirty or removed  -> full re-query, or
      (b) a dirty material is now closer than its k-th  -> merged in.
    Every other point kept its distance to j, so nothing else can enter j's
    list: the result equals knn_all(pool, k) (tests/test_similarity.py).

    Returns (neighbours, changed): ``changed`` = materials whose list differs
    from ``prev`` (ids or similarity) plus all dirty ones; only their entries
    need rewriting.
    """
    n = len(pool.ids)
    if prev is None or prev.k != k:
        nb = knn_all(pool, k, oversample=oversample, threads=threads, chunk=chunk)
        return nb, set(nb.ids.tolist())

    dirty = set(dirty) & set(pool.ids.tolist())
    gone = dirty | set(removed)
    prev_row = {m: i for i, m in enumerate(prev.ids.tolist())}

    requery = np.zeros(n, dtype=bool)
    for j, m in enumerate(pool.ids.tolist()):
        i = prev_row.get(m)
        if m in dirty or i is None or any(x in gone for x in prev.nbr[i] if x != EMPTY):
            requery[j] = True

    out_nbr = np.full((n, k), EMPTY, dtype=pool.ids.dtype)
    out_d2 = np.full((n, k), np.inf)
    out_cos = np.full((n, k), np.nan)

    # (a) full re-query
    rq = np.flatnonzero(requery)
    if len(rq):
        nb = knn_query(pool, rq, k, oversample=oversample, threads=threads, chunk=chunk)
        out_nbr[rq], out_d2[rq], out_cos[rq] = nb.nbr, nb.d2, nb.cos

    # (b) unaffected rows: old list + candidates among the dirty rows
    keep_pos = np.flatnonzero(~requery)
    if len(keep_pos):
        old = np.array([prev_row[m] for m in pool.ids[keep_pos]], dtype=np.int64)
        on, od2, ocos = prev.nbr[old], prev.d2[old], prev.cos[old]
        valid = on != EMPTY
        rr = np.repeat(np.arange(len(keep_pos)), k)[valid.ravel()]
        cc = pool.positions(on[valid])
        d2s, dots = [od2[valid]], [ocos[valid] * np.sqrt(
            pool.sq[keep_pos[rr]] * pool.sq[cc])]
        rows, cols = [rr], [cc]

        dpos = pool.positions(sorted(dirty)) if dirty else np.zeros(0, np.int64)
        if len(dpos):
            DT = pool.X[dpos].T.tocsr()           # small: only the dirty rows
            ntop = k + 1 + oversample
            for s in range(0, len(keep_pos), chunk):
                q = keep_pos[s:s + chunk]
                S = topn_dot(pool.X[q], DT, ntop, threads)
                r = np.repeat(np.arange(S.shape[0]), np.diff(S.indptr)) + s
                c = dpos[S.indices]
                dot = S.data.astype(np.float64)
                rows.append(r), cols.append(c), dots.append(dot)
                d2s.append(np.maximum(pool.sq[keep_pos[r]] + pool.sq[c] - 2.0 * dot, 0.0))
        r = np.concatenate(rows)
        c = np.concatenate(cols)
        nb = _assemble(pool, keep_pos, r, c, np.concatenate(d2s), np.concatenate(dots), k)
        # keep stored values bit-identical where the neighbour did not change
        out_nbr[keep_pos], out_d2[keep_pos], out_cos[keep_pos] = nb.nbr, nb.d2, nb.cos

    result = Neighbours(pool.ids.copy(), out_nbr, out_d2, out_cos)

    changed = set(dirty)
    for j, m in enumerate(result.ids.tolist()):
        i = prev_row.get(m)
        if i is None or not np.array_equal(prev.nbr[i], result.nbr[j]) \
                or not np.allclose(prev.cos[i], result.cos[j], rtol=0, atol=1e-6,
                                   equal_nan=True):
            changed.add(m)
    return result, changed
