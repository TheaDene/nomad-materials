"""
Cost of the kNN before running it, from the MBTR store alone.

The sparse kNN (knn.py) walks, for every query, the inverted-index list of
each of its non-zero columns. With df_c = number of materials that have a
value in column c, the work of all materials against all materials is

    W = sum_c df_c^2          (multiply-adds)

and one material q costs sum_{c in q} df_c. W does not depend on how the
pool is cut into blocks: blocking bounds the memory per process, more
processes divide the wall time. This module computes df_c in one pass over
the shards (no dot products), reports W, the dominant columns (as element
pairs/triplets of the MBTR layout) and the memory per block for given
settings, and can measure the rate (multiply-adds per second) on a sample to
turn W into hours.

    python -m nomad_materials.data_processing.materials_db.knn_cost STORE_DIR \\
        [--knn-block-rows N | --knn-max-memory-gb X] [--sample 20000]

STORE_DIR is a feature store (<root>/mbtr-<hash>).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .knn import BYTES_PER_BLOCK_NNZ, knn_blocked
from .layout import MaterialsSettings
from .store import FeatureStore


def open_store(store_dir) -> FeatureStore:
    cfg = json.loads((Path(store_dir) / "store.json").read_text())
    return FeatureStore(store_dir, cfg["config_hash"], cfg["n_features"])


def column_counts(store: FeatureStore, recs=None) -> tuple[np.ndarray, np.ndarray]:
    """(columns, df) over the live rows (or ``recs``), one shard at a time."""
    recs = list(store.live().values()) if recs is None else list(recs)
    by_shard: dict[str, list[int]] = {}
    for r in recs:
        by_shard.setdefault(r.shard, []).append(r.row)
    cols, counts = [], []
    for stem, rows in by_shard.items():
        S = sp.load_npz(store.shard_dir / f"{stem}.features.npz").tocsr()[sorted(rows)]
        c, n = np.unique(S.indices, return_counts=True)
        cols.append(c)
        counts.append(n)
        del S
    if not cols:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    c = np.concatenate(cols)
    n = np.concatenate(counts)
    uniq, inv = np.unique(c, return_inverse=True)
    return uniq, np.bincount(inv, weights=n).astype(np.int64)


class ColumnLabels:
    """Column of the MBTR layout -> 'k2 O-O' / 'k3 O-Si-O' (dscribe)."""

    def __init__(self, species, mbtr_config):
        from .mbtr import MBTRCalculator

        calc = MBTRCalculator(species, mbtr_config=mbtr_config)
        self.k2_dim = calc.k2_dim
        starts, names = [], []
        for i, a in enumerate(calc.species):
            for b in calc.species[i:]:
                loc = calc._k2.get_location((a, b))
                starts.append(loc.start)
                names.append(f"k2 {a}-{b}")
        k3 = {}
        for a in calc.species:
            for b in calc.species:
                for c in calc.species:
                    try:
                        loc = calc._k3.get_location((a, b, c))
                    except Exception:  # noqa: BLE001
                        continue
                    k3.setdefault(loc.start, f"k3 {a}-{b}-{c}")
        for start, name in k3.items():
            starts.append(self.k2_dim + start)
            names.append(name)
        order = np.argsort(starts)
        self.starts = np.asarray(starts)[order]
        self.names = [names[i] for i in order]

    def __call__(self, col: int) -> str:
        i = int(np.searchsorted(self.starts, col, side="right")) - 1
        return self.names[i] if i >= 0 else "?"

    def groups(self, cols: np.ndarray) -> np.ndarray:
        """Index into ``names`` for every column (vectorised)."""
        return np.searchsorted(self.starts, cols, side="right") - 1


def estimate(store: FeatureStore, settings: MaterialsSettings | None = None, *,
             top: int = 20, labels: bool = True) -> dict:
    """W, row and column statistics, the dominant columns and the blocking
    (neighbours.plan with ``settings``) with its memory per block."""
    from .neighbours import plan

    settings = settings or MaterialsSettings()
    state = store.state()
    live = store.live(state)
    recs = list(live.values())
    nnz = np.asarray(store.row_nnz(recs), dtype=np.int64)
    cols, df = column_counts(store, recs)
    W = int(np.dot(df.astype(np.float64), df.astype(np.float64)))
    blocks, limit = plan(store, settings, state)
    block_nnz = [int(sum(store.row_nnz(b))) for b in blocks]
    order = np.argsort(-df)[:top]
    namer = None
    if labels:
        try:
            info = json.loads((store.root / "store.json").read_text())
            namer = ColumnLabels(info["species"], info["mbtr_config"])
        except Exception:  # noqa: BLE001  (labels are a convenience)
            namer = None
    reserve = settings.knn_query_batch * (float(nnz.mean() if len(nnz) else 0) * 16)
    by_combination = []
    if namer is not None and len(cols):
        g = namer.groups(cols)
        work = np.bincount(g, weights=df.astype(np.float64) ** 2,
                           minlength=len(namer.names))
        for i in np.argsort(-work)[:top]:
            if work[i] > 0:
                by_combination.append({"label": namer.names[i],
                                       "share_of_work": float(work[i] / W)})
    return {
        "n_rows": len(recs), "n_features": store.n_features,
        "nnz_total": int(nnz.sum()),
        "nnz_per_row": {"median": float(np.median(nnz)) if len(nnz) else 0,
                        "mean": float(nnz.mean()) if len(nnz) else 0,
                        "p95": float(np.percentile(nnz, 95)) if len(nnz) else 0,
                        "max": int(nnz.max()) if len(nnz) else 0},
        "n_columns_used": len(cols),
        "work_multiply_adds": W,
        "work_per_query_mean": W / len(recs) if recs else 0,
        "work_by_element_combination": by_combination,
        "top_columns": [{"column": int(cols[i]), "df": int(df[i]),
                         "share_of_work": float(df[i] ** 2 / W) if W else 0,
                         **({"label": namer(int(cols[i]))} if namer else {})}
                        for i in order],
        "blocking": {"n_blocks": len(blocks), "max_block_nnz": limit,
                     "block_rows": [len(b) for b in blocks],
                     "memory_per_block_gb": [round((n * BYTES_PER_BLOCK_NNZ + reserve)
                                                   / 1e9, 3) for n in block_nnz]},
    }


def measure_rate(store: FeatureStore, settings: MaterialsSettings | None = None, *,
                 sample: int = 20_000, seed: int = 0) -> dict:
    """Time the blocked kNN of a random sample of rows against itself and
    relate it to that sample's W: multiply-adds per second. A small sample
    has relatively more fixed overhead per call, so the rate is a lower
    bound for the full run."""
    settings = settings or MaterialsSettings()
    live = store.live()
    ids = sorted(live)
    rng = np.random.default_rng(seed)
    if len(ids) > sample:
        ids = sorted(rng.choice(ids, sample, replace=False).tolist())
    recs = [live[m] for m in ids]
    X = store.load_records(recs)
    _, df = column_counts(store, recs)
    W = float(np.dot(df.astype(np.float64), df.astype(np.float64)))
    pos = {m: i for i, m in enumerate(ids)}
    t0 = time.perf_counter()
    knn_blocked([(np.asarray(ids), X)], ids, lambda q: X[[pos[m] for m in q]],
                settings.k, threads=settings.threads(),
                query_batch=settings.knn_query_batch)
    seconds = time.perf_counter() - t0
    return {"n_sample": len(ids), "work_multiply_adds": W, "seconds": seconds,
            "rate_per_s": W / seconds if seconds else None,
            "threads": settings.threads()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("store_dir")
    ap.add_argument("--knn-block-rows", type=int, default=None)
    ap.add_argument("--knn-max-memory-gb", type=float, default=None)
    ap.add_argument("--sample", type=int, default=0,
                    help="also time the kNN on this many rows (0 = no timing)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--no-labels", action="store_true")
    args = ap.parse_args(argv)
    settings = MaterialsSettings(knn_block_rows=args.knn_block_rows,
                                 knn_max_memory_gb=args.knn_max_memory_gb,
                                 knn_threads=args.threads)
    store = open_store(args.store_dir)
    est = estimate(store, settings, labels=not args.no_labels)
    if args.sample:
        rate = measure_rate(store, settings, sample=args.sample)
        est["rate"] = rate
        if rate["rate_per_s"]:
            est["estimated_hours_one_process"] = round(
                est["work_multiply_adds"] / rate["rate_per_s"] / 3600, 3)
    print(json.dumps(est, indent=1))


if __name__ == "__main__":
    main()
