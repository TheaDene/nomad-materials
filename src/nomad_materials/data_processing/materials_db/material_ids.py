"""
NOMAD's bulk material_id, recomputed for entries whose archive has none.

NOMAD (nomad-lab normalizing/material.py + nomad-normalizer-plugin-system
1.0.5) computes it from the entry's representative run.system:

  atoms   labels -> normalized_atom_labels, positions and lattice_vectors
          (m) * 1e10, pbc = atoms.periodic
  symm    matid.SymmetryAnalyzer(atoms, symmetry_tol=config.normalize.
          symmetry_tolerance)  (0.1 A)
  id      material_id_bulk(space group number,
                           get_wyckoff_sets_conventional(return_parameters=True))
          = sha512("<spg> <element> <wyckoff letter> <n>, ...") -> 28 chars

The functions below reuse nomad's normalized_atom_labels, material_id_bulk and
the configured tolerance, so only the system choice and the Atoms
construction are re-implemented. atoms_from_archive_system ->
symmetry_analyzer also gives the MatID structures of entries whose archive
lacks the conventional cell, symmetry or Wyckoff sets
(nomad_data.matid_structure), from NOMAD's representative system (the
topology's "original", or run[0].system[-1] when flagged): NOMAD's conventional cell is
get_conventional_system() of this same SymmetryAnalyzer (nomad
normalizing/results.py, structures_bulk). Representative system: the one flagged
``is_representative`` by NOMAD, else the last one (NOMAD's own fallback when
no workflow/calculation points to a system).

Validated on 300 entries that have a material_id in their archive: 297
agree. The 3 others are zincblende-type F-43m structures where MatID's 4a/4c
assignment depends on the origin; NOMAD itself has both IDs for these
materials (e.g. InP: SfBmsIYoMrgMfdnLmh-FHg-aA6-E and
u-yTkkwnaeU9Pcos8z6yKWa9CSs_).

The structural type is NOT checked (NOMAD only assigns a bulk material_id to
systems MatID classifies as bulk); callers only use this for materials the
search index lists as bulk.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

REPR_SYSTEM_REQUIRED = {
    "metadata": {"entry_id": "*"},
    "run[0]": {"system": {"is_representative": "*", "atoms": {
        "labels": "*", "species": "*", "positions": "*", "lattice_vectors": "*",
        "periodic": "*"}}},
}
METHOD = "matid-symmetry-hash (nomad material_id_bulk, symmetry_tol 0.1)"


def symmetry_tolerance() -> float:
    from nomad.config import config
    return float(config.normalize.symmetry_tolerance)


def cell_method() -> str:
    """Identifies how MatID structures (conventional cell, symmetry, Wyckoff
    sets; nomad_data.matid_structure) are computed; stored with each, cached
    ones with another value are recomputed. Change the prefix whenever the
    chain changes."""
    return ("representative-system/matid-conventional+symmetry+wyckoff/"
            f"symmetry_tol={symmetry_tolerance()}")


def representative_system(systems: list) -> dict | None:
    """The system NOMAD normalizes: flagged is_representative, else the last."""
    if not systems:
        return None
    return next((s for s in systems if s.get("is_representative")), systems[-1])


def atoms_from_archive_system(a: dict):
    """run.system.atoms (archive JSON, SI) -> ase.Atoms, as the system
    normalizer builds it."""
    import ase
    from nomad.normalizing.optimade import normalized_atom_labels

    labels = a.get("labels")
    if labels:
        labels = normalized_atom_labels(labels)
    else:
        labels = [ase.data.chemical_symbols[z] for z in a["species"]]
    atoms = ase.Atoms(symbols=labels)
    atoms.set_pbc(a.get("periodic") or [False, False, False])
    atoms.set_positions(1e10 * np.asarray(a["positions"], dtype=float))
    if a.get("lattice_vectors") is not None:
        atoms.set_cell(1e10 * np.asarray(a["lattice_vectors"], dtype=float))
    return atoms


def symmetry_analyzer(atoms):
    from matid import SymmetryAnalyzer
    return SymmetryAnalyzer(atoms, symmetry_tol=symmetry_tolerance())


def bulk_material_id(atoms, sa=None) -> str:
    from nomad.normalizing.common import material_id_bulk

    sa = sa or symmetry_analyzer(atoms)
    return material_id_bulk(sa.get_space_group_number(),
                            sa.get_wyckoff_sets_conventional(return_parameters=True))


def material_id_from_hit(hit: dict) -> tuple[str | None, str | None]:
    """REPR_SYSTEM_REQUIRED hit -> (computed material_id, None) or
    (None, reason)."""
    runs = (hit.get("archive") or {}).get("run") or []
    systems = (runs[0].get("system") or []) if runs else []
    system = representative_system(systems)
    if system is None:
        return None, "no run.system"
    try:
        atoms = atoms_from_archive_system(system.get("atoms") or {})
        return bulk_material_id(atoms), None
    except Exception as exc:  # noqa: BLE001  (bad systems fail in many ways)
        return None, f"{type(exc).__name__}: {exc}"[:200]


def computed_material_ids(fetch: Callable, entry_ids: list[str], cache: Path, *,
                          batch: int = 20, log=print) -> dict[str, dict]:
    """{entry_id: {"computed_material_id": id or None, "error": reason or None,
    "method": METHOD}} for ``entry_ids``; ``fetch(ids)`` returns
    REPR_SYSTEM_REQUIRED hits. Results (also failures) are cached in
    ``cache`` (jsonl), entries NOMAD did not return are asked again next time."""
    done: dict[str, dict] = {}
    if cache.exists():
        with open(cache) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    done[r["entry_id"]] = r
    todo = [e for e in entry_ids if e not in done]
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        lines = []
        for hit in fetch(chunk):
            eid = hit.get("entry_id") or (((hit.get("archive") or {}).get("metadata")
                                          or {}).get("entry_id"))
            if eid not in chunk:
                continue
            mid, err = material_id_from_hit(hit)
            done[eid] = {"entry_id": eid, "computed_material_id": mid, "error": err,
                         "method": METHOD}
            lines.append(json.dumps(done[eid]))
        if lines:
            with open(cache, "a") as fh:
                fh.write("\n".join(lines) + "\n")
    if todo:
        log(f"material_id computed for {len(todo)} entries without one in their "
            "archive")
    return {e: done[e] for e in entry_ids if e in done}
