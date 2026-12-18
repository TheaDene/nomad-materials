"""
Compaction of the stores under a root (layout.py), between runs.

Workers append small shards (one per writer and flush); after many runs a
store consists of thousands of files, and reading one kNN block means opening
many of them. Compaction rewrites a store sorted by material_id:

  compact_for_knn   the MBTR store, one shard per kNN block exactly as
                    compute_neighbours will cut it (same settings), so each
                    block is read from one file
  compact_stores    the JSON stores (records, entry locations, neighbour
                    lists), in shards of ``records_per_shard``

Both must run while NO other process writes to the root (they delete the old
shards once the new ones are complete). Results do not change.

Pruning removes materials whose materials entry no longer exists (its upload
was deleted, or its config file no longer lists it), so they stop being
neighbours of anything: orphaned_materials finds them, prune_materials
appends deletion markers to every store (safe while others write) and
returns the materials whose neighbour lists named them, to be recomputed.
Every run of the action does both at its start (runner.prune), when it
reads from the installation (source oasis).

    python -m nomad_materials.data_processing.materials_db.maintenance ROOT \\
        [--knn-block-rows N | --knn-max-memory-gb X] [--species all]
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable

from .jsonstore import new_generation, new_tag
from .layout import MaterialsRoot, MaterialsSettings


def compact_for_knn(root, settings: MaterialsSettings | None = None, *,
                    make_calc: Callable | None = None) -> dict:
    """MBTR store -> one shard per kNN block (neighbours.plan with the same
    settings). Returns {n_blocks, n_rows, shards}."""
    from .neighbours import _calc, plan

    settings = settings or MaterialsSettings()
    root = root if isinstance(root, MaterialsRoot) else MaterialsRoot(root)
    store = root.features(_calc(make_calc, settings))
    blocks, limit = plan(store, settings)
    written = store.compact(new_generation(),
                            blocks=[[r.material_id for r in b] for b in blocks])
    return {"n_blocks": len(blocks), "max_block_nnz": limit,
            "n_rows": sum(len(b) for b in blocks),
            "shards": written.split(",") if written else []}


def compact_stores(root, settings: MaterialsSettings | None = None, *,
                   make_calc: Callable | None = None,
                   records_per_shard: int = 100_000) -> dict:
    """records, entries and the neighbour lists of the current descriptor."""
    from .neighbours import _calc

    settings = settings or MaterialsSettings()
    root = root if isinstance(root, MaterialsRoot) else MaterialsRoot(root)
    calc = _calc(make_calc, settings)
    out = {}
    for name, stores in (("records", [root.records]), ("entries", root.all_entries()),
                         ("neighbours", [root.neighbours(calc.hash)])):
        out[name] = sum(len(store.compact(records_per_shard=records_per_shard))
                        for store in stores)
    return out


def orphaned_materials(root, keep: Iterable[str],
                       entry_exists: Callable[[list[str]], set[str]]) -> set[str]:
    """Materials of the stores whose materials entry is gone: not in ``keep``
    (the materials being built now) and with an entry location whose entry_id
    ``entry_exists`` (entry_ids -> those in the search index) does not
    report. A material without an entry location is kept: its entry may still
    be being built by another run.

    The location is the newest entry of each account: a material is kept as
    long as one account's still exists."""
    root = root if isinstance(root, MaterialsRoot) else MaterialsRoot(root)
    keep = set(keep)
    located: dict[str, set] = {}
    for store in root.all_entries():
        for m, r in store.latest().items():
            if m not in keep and r.get("entry_id"):
                located.setdefault(m, set()).add(r["entry_id"])
    if not located:
        return set()
    existing = entry_exists(sorted(set().union(*located.values())))
    return {m for m, entry_ids in located.items() if not entry_ids & existing}


def prune_materials(root, settings: MaterialsSettings | None, remove: Iterable[str],
                    *, make_calc: Callable | None = None) -> set[str]:
    """Delete ``remove`` from every store: material records, entry locations,
    MBTR rows and neighbour lists of the current descriptor (deletion
    markers, so the kNN pool no longer contains them). Returns the remaining
    materials whose neighbour lists named one of them: their lists must be
    recomputed (neighbours.compute_neighbours(query_ids=...))."""
    from .neighbours import _calc

    remove = set(remove)
    if not remove:
        return set()
    settings = settings or MaterialsSettings()
    root = root if isinstance(root, MaterialsRoot) else MaterialsRoot(root)
    calc = _calc(make_calc, settings)
    neighbours = root.neighbours(calc.hash)
    stale = {m for m, r in neighbours.latest().items() if m not in remove
             and any(n[0] in remove for n in r.get("neighbours") or [])}
    generation, tag = new_generation(), new_tag("prune")
    for store in (root.records, *root.all_entries(), neighbours):
        with store.writer(generation, tag) as w:
            for m in sorted(remove):
                w.delete(m)
    with root.features(calc).writer(generation, tag) as w:
        for m in sorted(remove):
            w.delete(m)
    return stale


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root")
    ap.add_argument("--knn-block-rows", type=int, default=None)
    ap.add_argument("--knn-max-memory-gb", type=float, default=None)
    ap.add_argument("--species", default="all")
    ap.add_argument("--records-per-shard", type=int, default=100_000)
    args = ap.parse_args(argv)
    settings = MaterialsSettings(species=args.species,
                                 knn_block_rows=args.knn_block_rows,
                                 knn_max_memory_gb=args.knn_max_memory_gb)
    print("MBTR store:", compact_for_knn(args.root, settings))
    print("JSON stores (shards):", compact_stores(args.root, settings,
                                                  records_per_shard=args.records_per_shard))


if __name__ == "__main__":
    main()
