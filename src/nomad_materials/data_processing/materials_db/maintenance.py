"""
Maintenance of the stores under a root (layout.py), by an administrator and
between runs: run it while no materials action is active.

    python -m nomad_materials.data_processing.materials_db.maintenance [ROOT]
        [--prune [--apply]]
        [--knn-block-rows N | --knn-max-memory-gb X] [--species all]

Without ROOT: the stores of this NOMAD installation's action, with its k and
species (nomad.yaml; run it in NOMAD's working directory if its paths are
relative).

Compaction (without --prune). Workers append small shards (one per writer and
flush); after many runs a store consists of thousands of files, and reading
one kNN block means opening many of them. Compaction rewrites a store sorted
by material_id:

  compact_for_knn   the MBTR store, one shard per kNN block exactly as
                    compute_neighbours will cut it (same settings), so each
                    block is read from one file
  compact_stores    the JSON stores (records, entry locations, neighbour
                    lists), in shards of ``records_per_shard``

The old shards are deleted once the new ones are complete. Results do not
change.

Pruning (--prune) is for materials whose entry no longer exists in NOMAD (its
upload was deleted): they stop being neighbours of anything. Without --apply it
only shows which. orphaned_materials finds them, prune_materials appends
deletion markers to every store; then the neighbour lists that named them are
computed again. Entries in NOMAD are not touched, and a pruned material is
computed again when it is in a run. The runs of the action never prune: a
missing entry does not make a material's results wrong.
"""
from __future__ import annotations

import argparse
import dataclasses
from collections.abc import Callable, Iterable
from pathlib import Path

from .jsonstore import new_generation, new_tag
from .layout import MaterialsRoot, MaterialsSettings

# material ids named in the output of --prune
MAX_SHOWN_IDS = 20
# entry ids per MongoDB query
QUERY_BATCH = 10_000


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


def located_materials(root) -> dict[str, set[str]]:
    """material_id -> the entry_ids recorded for it: the newest entry of each
    account."""
    root = root if isinstance(root, MaterialsRoot) else MaterialsRoot(root)
    located: dict[str, set] = {}
    for store in root.all_entries():
        for m, r in store.latest().items():
            if r.get("entry_id"):
                located.setdefault(m, set()).add(r["entry_id"])
    return located


def orphaned_materials(root, entry_exists: Callable[[list[str]], set[str]]
                       ) -> set[str]:
    """Materials of the stores whose entry is gone: ``entry_exists``
    (entry_ids -> those that exist) reports none of the entries recorded for
    them. A material without a recorded entry is kept: it was computed by a
    run that has not finished."""
    located = located_materials(root)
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


def _entries_in_nomad(entry_ids: list[str]) -> set[str]:
    """Those of ``entry_ids`` that exist, from NOMAD's database (MongoDB). Not
    from the search index: that is empty while it is being rebuilt."""
    from nomad import infrastructure
    from nomad.processing import Entry

    if infrastructure.mongo_client is None:
        infrastructure.setup_mongo()
    found: set[str] = set()
    for i in range(0, len(entry_ids), QUERY_BATCH):
        found.update(Entry.objects(
            entry_id__in=entry_ids[i:i + QUERY_BATCH]).scalar("entry_id"))
    return found


def prune(root: MaterialsRoot, settings: MaterialsSettings, *, apply: bool) -> None:
    """The command --prune: show the orphaned materials; with ``apply`` remove
    them and compute the neighbour lists that named them again."""
    from .neighbours import compute_neighbours

    n_located = len(located_materials(root))
    orphans = sorted(orphaned_materials(root, _entries_in_nomad))
    print(f"{len(orphans)} of {n_located} materials with an entry have none in "
          "NOMAD any more" + ("" if orphans else ": nothing to remove"))
    if not orphans:
        return
    print("  " + ", ".join(orphans[:MAX_SHOWN_IDS])
          + (f", ... ({len(orphans) - MAX_SHOWN_IDS} more)"
             if len(orphans) > MAX_SHOWN_IDS else ""))
    if not apply:
        print("nothing was changed; --apply removes them from the stores")
        return
    stale = prune_materials(root, settings, orphans)
    if stale:
        compute_neighbours(root, settings, query_ids=stale)
    print(f"removed {len(orphans)} materials from the stores, computed "
          f"{len(stale)} neighbour lists again that named them")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Maintenance of the materials action's stores, while no "
                    "materials action is active: compacts them, or (--prune) "
                    "removes materials whose entry was deleted from NOMAD.")
    ap.add_argument("root", nargs="?", default=None,
                    help="the stores (default: those of this NOMAD installation)")
    ap.add_argument("--prune", action="store_true",
                    help="show the materials whose entry no longer exists in "
                         "NOMAD, instead of compacting")
    ap.add_argument("--apply", action="store_true",
                    help="with --prune: remove them from the stores")
    ap.add_argument("--knn-block-rows", type=int, default=None)
    ap.add_argument("--knn-max-memory-gb", type=float, default=None)
    ap.add_argument("--species", default=None)
    ap.add_argument("--records-per-shard", type=int, default=100_000)
    args = ap.parse_args(argv)
    if args.apply and not args.prune:
        ap.error("--apply is for --prune only")
    root, settings = args.root, MaterialsSettings()
    if root is None or args.prune:             # --prune asks NOMAD anyway
        from nomad_materials.actions.materials import activities

        options = activities.load_options()
        settings = activities._run_options(options).settings({})
        root = root or activities._stores(options).root
    root = Path(root).expanduser().absolute()
    if not (root / "records").is_dir():
        ap.error(f"there are no stores in {root}")
    print(f"stores: {root}")
    given = {"species": args.species, "knn_block_rows": args.knn_block_rows,
             "knn_max_memory_gb": args.knn_max_memory_gb}
    settings = dataclasses.replace(
        settings, **{k: v for k, v in given.items() if v is not None})
    if args.prune:
        prune(MaterialsRoot(root), settings, apply=args.apply)
        return
    print("MBTR store:", compact_for_knn(root, settings))
    print("JSON stores (shards):", compact_stores(
        root, settings, records_per_shard=args.records_per_shard))


if __name__ == "__main__":
    main()
