"""
MatID as NOMAD runs it, for the pipeline's MatID structures
(nomad_data.matid_structure: entries whose topology has no conventional cell
with atoms and Wyckoff sets) and to check that chain against NOMAD's own
bulk material_id.

NOMAD (nomad-lab normalizing/material.py + nomad-normalizer-plugin-system
1.0.5) computes the bulk material_id from the entry's representative system:

  atoms   labels -> normalized_atom_labels, positions and lattice_vectors
          (m) * 1e10, pbc = atoms.periodic
  symm    matid.SymmetryAnalyzer(atoms, symmetry_tol=config.normalize.
          symmetry_tolerance)  (0.1 A)
  id      material_id_bulk(space group number,
                           get_wyckoff_sets_conventional(return_parameters=True))
          = sha512("<spg> <element> <wyckoff letter> <n>, ...") -> 28 chars

atoms_from_archive_system and symmetry_analyzer reuse nomad's
normalized_atom_labels and the configured tolerance; NOMAD's conventional
cell is get_conventional_system() of this same SymmetryAnalyzer (nomad
normalizing/results.py, structures_bulk). bulk_material_id reproduces
NOMAD's id with this chain (tests/test_material_ids.py).

Validated on 300 entries that have a material_id in their archive: 297
agree. The 3 others are zincblende-type F-43m structures where MatID's 4a/4c
assignment depends on the origin; NOMAD itself has both IDs for these
materials (e.g. InP: SfBmsIYoMrgMfdnLmh-FHg-aA6-E and
u-yTkkwnaeU9Pcos8z6yKWa9CSs_).

NOMAD's material_id is no longer recomputed for entries whose archive has
none (2026-12-07): the pipeline's material-id check only compares the
archive's id with the index's (pipeline._check_material_ids).
"""
from __future__ import annotations

import numpy as np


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
