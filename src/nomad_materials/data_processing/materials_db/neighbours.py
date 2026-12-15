"""
Step 2 of 3 (see layout.py): the k nearest neighbours of materials, among
ALL materials that have an MBTR row in the feature store.

The pool is cut into blocks of candidates (FeatureStore.plan_blocks): one
block = everything at once; several = bounded memory per block, and blocks
can run in separate processes or jobs (``block`` argument) with a final
``merge_blocks``. The result is the same for every blocking (knn.py,
knn_blocked); tests/test_knn_pool.py checks it.

Results go to the neighbours store (key material_id):
  {"material_id", "neighbours": [[material_id, d2, cosine], ...] by rank,
   "k", "built", "changed", "descriptor_hash"}
"built" identifies the build that wrote the list (the same for all lists of
one build: graph_stats.py checks it); "changed" is the build in which the
list's content last changed (a list that a new build finds equal keeps its
earlier values and "changed"). Entries carry "changed" (knn_built), so an
entry whose list did not change stays identical.
and the run's settings to knn.json next to it.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from .jsonstore import new_generation, new_tag
from .knn import (
    BYTES_PER_BLOCK_NNZ,
    EMPTY,
    Neighbours,
    knn_blocked,
    merge_neighbours,
    require_topn_backend,
)
from .layout import MaterialsRoot, MaterialsSettings
from .rows import DESCRIPTOR
from .timing import PipelineTimer, knn_thread_info, os_thread_count


def _calc(make_calc, settings):
    from .pipeline import EntryMBTR, resolve_species

    return (make_calc or EntryMBTR)(resolve_species(settings.species, {}))


def max_block_nnz(settings: MaterialsSettings, mean_row_nnz: float) -> int | None:
    """Non-zero values per block that fit settings.knn_max_memory_gb, after
    reserving room for one query batch (its rows and the top-n output)."""
    if not settings.knn_max_memory_gb:
        return None
    budget = settings.knn_max_memory_gb * 1e9
    ntop = settings.k + 1 + settings.knn_oversample
    reserve = settings.knn_query_batch * (mean_row_nnz * 16 + ntop * 24)
    n = int((budget - reserve) / BYTES_PER_BLOCK_NNZ)
    if n <= 0:
        raise ValueError(f"knn_max_memory_gb={settings.knn_max_memory_gb} is too small "
                         f"for knn_query_batch={settings.knn_query_batch}")
    return n


def plan(store, settings: MaterialsSettings, state=None):
    """(blocks of Records, max_block_nnz used)."""
    state = state if state is not None else store.state()
    live = store.live(state)
    limit = None
    if settings.knn_max_memory_gb and live:
        nnz = store.row_nnz(list(live.values()))
        limit = max_block_nnz(settings, float(np.mean(nnz)))
    return store.plan_blocks(block_rows=settings.knn_block_rows, max_block_nnz=limit,
                             state=state), limit


# relative tolerance under which a recomputed distance or similarity counts
# as unchanged (the same inputs give the same floats up to summation order)
SAME_VALUE_RTOL = 1e-9


def same_list(new: list, old: list) -> bool:
    """Same neighbours in the same order with the same values (up to
    SAME_VALUE_RTOL)."""
    return len(new) == len(old) and all(
        a[0] == b[0] and all(abs(x - y) <= SAME_VALUE_RTOL * max(1.0, abs(y))
                             for x, y in zip(a[1:], b[1:]))
        for a, b in zip(new, old))


def neighbour_records(nb: Neighbours, descriptor_hash: str, built: str,
                      previous: dict | None = None) -> Iterable[dict]:
    """Store rows of ``nb``. A list equal to its ``previous`` row (same k
    and descriptor) keeps that row's values and "changed" stamp."""
    previous = previous or {}
    for i, m in enumerate(nb.ids.tolist()):
        row = [[str(nb.nbr[i, j]), float(nb.d2[i, j]), float(nb.cos[i, j])]
               for j in range(nb.k) if nb.nbr[i, j] != EMPTY]
        changed = built
        old = previous.get(m)
        if (old and old.get("k") == nb.k
                and old.get("descriptor_hash") == descriptor_hash
                and same_list(row, old.get("neighbours") or [])):
            row = old["neighbours"]
            changed = old.get("changed") or old.get("built") or built
        yield {"material_id": m, "neighbours": row, "k": nb.k, "built": built,
               "changed": changed, "descriptor_hash": descriptor_hash}


def compute_neighbours(root, settings: MaterialsSettings | None = None, *,
                       query_ids: Iterable[str] | None = None,
                       make_calc: Callable | None = None, block: int | None = None,
                       partial_dir: os.PathLike | None = None, log=print,
                       timer: PipelineTimer | None = None) -> dict:
    """Neighbour lists of ``query_ids`` (default: every material with an
    MBTR row) against every material in the feature store; written to the
    neighbours store. Returns a report (n_pool, n_query, n_blocks, ...).

    Distributed use: ``block=i`` computes only block i and saves its partial
    result to ``partial_dir`` (nothing is written to the neighbours store);
    ``merge_blocks`` then combines all partial results. Every block job must
    see the same feature store (no writes in between)."""
    settings = settings or MaterialsSettings()
    root = root if isinstance(root, MaterialsRoot) else MaterialsRoot(root)
    timer = timer or PipelineTimer()
    calc = _calc(make_calc, settings)
    store = root.features(calc)
    with timer.stage("knn_plan") as t:
        state = store.state()
        live = store.live(state)
        qids = sorted(set(query_ids) & set(live)) if query_ids is not None \
            else sorted(live)
        blocks, limit = plan(store, settings, state)
        t.update(n_pool=len(live), n_query=len(qids), n_blocks=len(blocks),
                 max_block_nnz=limit, block_rows=settings.knn_block_rows)
    report = {"n_pool": len(live), "n_query": len(qids), "n_blocks": len(blocks),
              "descriptor_hash": calc.hash}
    if len(live) <= 1 or not qids:
        if not qids:
            return report
        blocks = []                      # one material: nothing to compare with
    require_topn_backend(len(live))
    threads = settings.threads()
    if block is not None:
        if partial_dir is None:
            raise ValueError("block=... needs partial_dir")
        if not 0 <= block < len(blocks):
            raise ValueError(f"block {block} does not exist ({len(blocks)} blocks)")
        blocks = [blocks[block]]

    def load_queries(ids):
        return store.load_records([live[m] for m in ids])

    def block_rows(blocks):
        for recs in blocks:
            yield np.asarray([r.material_id for r in recs]), store.load_records(recs)

    block_log = timer.counts.setdefault("knn_blocks", [])
    t_block = [time.perf_counter()]

    def on_block(i, index, part):
        now = time.perf_counter()
        block_log.append({"block": i if block is None else block,
                          "n_candidates": len(index.ids), "nnz": index.nnz,
                          "seconds": round(now - t_block[0], 3)})
        t_block[0] = now

    os_threads_before = os_thread_count()
    with timer.stage("knn", k=settings.k, n_pool=len(live), n_query=len(qids),
                     n_blocks=len(blocks), n_threads_passed=threads) as t:
        t0 = time.perf_counter()
        nb = knn_blocked(block_rows(blocks), qids, load_queries, settings.k,
                         oversample=settings.knn_oversample, threads=threads,
                         query_batch=settings.knn_query_batch, on_block=on_block)
        t["knn_s"] = time.perf_counter() - t0
    with timer.stage("knn_thread_probe") as t:
        t.update(knn_thread_info(threads), os_threads_before_knn=os_threads_before,
                 os_threads_after_knn=os_thread_count())
    if block is not None:
        path = Path(partial_dir) / f"block-{block:05d}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        nb.save(path)
        report["partial"] = str(path)
        return report
    write_neighbours(root, calc, settings, nb, timer=timer)
    n_with = int((nb.nbr[:, 0] != EMPTY).sum()) if nb.k and len(nb.ids) else 0
    report.update(n_with_neighbours=n_with)
    log(f"kNN: {len(qids)} materials against {len(live)} in {len(blocks)} "
        f"block(s); {n_with} with neighbours")
    return report


def merge_blocks(root, settings: MaterialsSettings, partial_dir: os.PathLike, *,
                 make_calc: Callable | None = None, timer=None) -> dict:
    """Combine the partial results of compute_neighbours(block=i) for all
    blocks and write them to the neighbours store."""
    root = root if isinstance(root, MaterialsRoot) else MaterialsRoot(root)
    calc = _calc(make_calc, settings)
    parts = [Neighbours.load(p) for p in sorted(Path(partial_dir).glob("block-*.npz"))]
    nb = merge_neighbours(parts, settings.k)
    write_neighbours(root, calc, settings, nb, timer=timer)
    return {"n_query": len(nb.ids), "n_blocks": len(parts)}


def write_neighbours(root: MaterialsRoot, calc, settings: MaterialsSettings,
                     nb: Neighbours, timer=None):
    timer = timer or PipelineTimer()
    # microseconds: the stamp identifies the build (graph_stats.py checks
    # that every list comes from the same full run; two runs in one second
    # must not look alike)
    from datetime import datetime, timezone
    built = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    with timer.stage("knn_write", n=len(nb.ids)):
        store = root.neighbours(calc.hash)
        previous = store.get_many(nb.ids.tolist())
        store.put_many(
            neighbour_records(nb, calc.hash, built, previous),
            generation=new_generation(),
            tag=new_tag(), records_per_shard=100_000)
        meta = {"k": settings.k, "metric": "cosine", "ranking": "euclidean",
                "built": built, "descriptors": [DESCRIPTOR],
                "species": list(calc.species), "mbtr_config": calc.mbtr_config,
                "descriptor_hash": calc.hash,
                "blocking": {"block_rows": settings.knn_block_rows,
                             "max_memory_gb": settings.knn_max_memory_gb}}
        path = root.knn_meta_path(calc.hash)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(meta, indent=1))
        os.replace(tmp, path)
