"""
Cheap check whether a structure has a non-empty MBTR k3 term, without
computing the MBTR.

dscribe keeps an atom triplet in k3 only if its weight
exp(-scale * perimeter) is at least ``threshold``, i.e. if the triangle
perimeter (periodic images included) is at most -ln(threshold) / scale
(18.42 A for mbtr.MBTR_CONFIG, 13.82 A before descriptor version 3).
Every side of such a triangle is at most half
the perimeter, so a neighbour list with cutoff perimeter / 2 around each atom
of the cell finds all of them.

Command line: scan the representatives stored in pipeline cache dirs
(``<cache_dir>/<key>/``, as written with the parser's ``cache_dir``):

    python -m nomad_materials.data_processing.materials_db.k3_coverage DIR [DIR ...]
"""
from __future__ import annotations

import math

import numpy as np

from .mbtr import MBTR_CONFIG


def k3_perimeter_cutoff(mbtr_config: dict = MBTR_CONFIG) -> float:
    w = mbtr_config["weighting"]["k3"]
    return -math.log(w["threshold"]) / w["scale"]


def min_triangle_perimeter(atoms, perimeter_cutoff: float) -> float:
    """Smallest perimeter of any atom triplet (periodic images included), or
    inf if none is <= ``perimeter_cutoff``."""
    from ase.neighborlist import neighbor_list

    i, D = neighbor_list("iD", atoms, perimeter_cutoff / 2.0)
    best = math.inf
    order = np.argsort(i, kind="stable")
    i, D = i[order], D[order]
    bounds = np.searchsorted(i, np.arange(len(atoms) + 1))
    # every triangle can be translated so that one vertex is an atom of the
    # cell: it is found from that atom's neighbours (each a distinct point)
    for a in range(len(atoms)):
        V = D[bounds[a]:bounds[a + 1]]
        if len(V) < 2:                                 # noqa: PLR2004
            continue
        d = np.linalg.norm(V, axis=1)
        p, q = np.triu_indices(len(V), k=1)
        per = d[p] + d[q] + np.linalg.norm(V[p] - V[q], axis=1)
        best = min(best, float(per.min()))
    return best if best <= perimeter_cutoff else math.inf


def has_k3_triplet(atoms, perimeter_cutoff: float = None) -> bool:
    cut = k3_perimeter_cutoff() if perimeter_cutoff is None else perimeter_cutoff
    return min_triangle_perimeter(atoms, cut) <= cut


# --------------------------------------------------------------------------- #
def cached_representatives(cache_dirs) -> dict:
    """material_id -> stored record of its representative (latest MBTR store
    record of each cache dir -> the entry in entries.jsonl)."""
    import glob
    import json
    import os

    out = {}
    for c in cache_dirs:
        entries = {}
        with open(os.path.join(c, "entries.jsonl")) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    entries[r["entry_id"]] = r
        for store in glob.glob(os.path.join(c, "mbtr-*")):
            latest = {}
            for f in sorted(glob.glob(os.path.join(store, "shards", "*.meta.json"))):
                with open(f) as fh:
                    for r in json.load(fh)["records"]:
                        latest[r["material_id"]] = r
            for mid, r in latest.items():
                e = entries.get(r.get("entry_id"))
                if e is not None and not e.get("skipped"):
                    out.setdefault(mid, e)
    return out


def main(argv=None):
    import argparse

    from .mbtr import atoms_from_representative_structure
    from .nomad_data import representative_structure_json

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cache_dirs", nargs="+")
    ap.add_argument("--cutoff", type=float, default=None,
                    help="perimeter cutoff in A (default: from MBTR_CONFIG)")
    args = ap.parse_args(argv)
    cut = k3_perimeter_cutoff() if args.cutoff is None else args.cutoff
    reps = cached_representatives(args.cache_dirs)
    bad = []
    for mid, e in sorted(reps.items()):
        atoms = atoms_from_representative_structure(representative_structure_json(e))
        if not has_k3_triplet(atoms, cut):
            sym = e.get("symmetry") or {}
            bad.append((mid, e.get("formula"), sym.get("space_group_symbol"),
                        sym.get("space_group_number"), len(atoms)))
    n = len(reps)
    print(f"perimeter cutoff {cut:.2f} A: {len(bad)} of {n} representatives "
          f"({100 * len(bad) / max(n, 1):.1f} %) have an empty k3")
    for row in bad:
        print("  {}  {}  {} ({})  {} atoms".format(*row))


if __name__ == "__main__":
    main()
