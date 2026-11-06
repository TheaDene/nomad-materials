"""
What the pipeline reads from NOMAD, and how.

Everything comes from the ``results`` section NOMAD already computed for each
entry, so the Action itself runs no symmetry analysis:

  results.material.material_id            grouping key
  results.material.symmetry               space group, prototype, ... of the
                                          representative (copied, not recomputed)
  results.material.chemical_formula_hill  formula
  results.properties.structures
        .structure_conventional           NOMAD's MatID conventional cell:
                                          lattice_parameters -> selection,
                                          positions -> representative structure
                                          and MBTR

NOMAD stores SI units (m, rad); everything here is converted to Angstrom and
degrees, the units the offline scripts and the schema JSON use.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

M_TO_ANGSTROM = 1e10

# `required` of POST /entries/archive/query
ARCHIVE_REQUIRED = {
    "metadata": {"entry_id": "*", "upload_id": "*"},
    "results": {
        "material": {
            "material_id": "*",
            "chemical_formula_hill": "*",
            "elements": "*",
            "symmetry": "*",
        },
        "properties": {"structures": {"structure_conventional": "*"}},
    },
}

# entries without (usable) structure_conventional: all systems of run[0], from
# which the representative one (as NOMAD picks it) gives the MatID cell
SYSTEM_REQUIRED = {
    "metadata": {"entry_id": "*", "upload_id": "*"},
    "results": {
        "material": {
            "material_id": "*",
            "chemical_formula_hill": "*",
            "elements": "*",
            "symmetry": "*",
        },
    },
    "run[0]": {"system": {"is_representative": "*", "atoms": {
        "lattice_vectors": "*", "positions": "*", "labels": "*", "species": "*",
        "periodic": "*"}}},
}

SYMMETRY_KEYS = ("space_group_symbol", "space_group_number", "crystal_system",
                 "bravais_lattice", "structure_name", "prototype_formula",
                 "prototype_aflow_id", "strukturbericht_designation", "point_group")


def _cellpar_from_vectors(cell: np.ndarray) -> np.ndarray:
    a, b, c = (np.linalg.norm(v) for v in cell)

    def ang(u, v):
        return math.degrees(math.acos(max(-1.0, min(1.0, float(
            np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))))))

    return np.array([a, b, c, ang(cell[1], cell[2]), ang(cell[0], cell[2]),
                     ang(cell[0], cell[1])])


def sorted_cellpar(cellpar) -> list[float]:
    """Lengths and angles each sorted descending, as conventional_cellpar() in
    analyze_material_similarity.py, so axis labelling does not matter."""
    cp = np.asarray(cellpar, float)
    return np.concatenate([np.sort(cp[:3])[::-1], np.sort(cp[3:])[::-1]]).tolist()


def conventional_from_archive(s: dict) -> Optional[dict]:
    """structure_conventional (SI) -> {symbols, cell [A], frac, cellpar [A, deg]}."""
    try:
        cell = np.asarray(s["lattice_vectors"], float) * M_TO_ANGSTROM
        cart = np.asarray(s["cartesian_site_positions"], float) * M_TO_ANGSTROM
        symbols = list(s["species_at_sites"])
    except (KeyError, TypeError, ValueError):
        return None
    if cell.shape != (3, 3) or len(cart) != len(symbols) or not symbols:
        return None
    if abs(np.linalg.det(cell)) < 1e-8:
        return None
    frac = np.linalg.solve(cell.T, cart.T).T % 1.0

    lp = s.get("lattice_parameters") or {}
    try:
        cellpar = np.array([lp["a"], lp["b"], lp["c"]], float) * M_TO_ANGSTROM
        cellpar = np.r_[cellpar, np.degrees([lp["alpha"], lp["beta"], lp["gamma"]])]
    except (KeyError, TypeError, ValueError):
        cellpar = _cellpar_from_vectors(cell)
    return {"symbols": symbols, "cell": cell.tolist(), "frac": frac.tolist(),
            "cellpar": sorted_cellpar(cellpar)}


def archive_material_id(hit: dict) -> Optional[str]:
    """results.material.material_id as written in the archive (may be None,
    and may differ from the material_id the search index has for the entry)."""
    return ((((hit.get("archive") or {}).get("results") or {}).get("material") or {})
            .get("material_id"))


def parse_hit(hit: dict) -> Optional[dict]:
    """One /entries/archive/query hit -> source entry record, or None when it
    lacks a conventional cell (skipped, and counted). ``material_id`` in the
    record is the ARCHIVE's (None if missing); run_pipeline groups entries by
    the material_id they were queried for, not by this one."""
    arch = hit.get("archive") or {}
    meta = arch.get("metadata") or {}
    res = arch.get("results") or {}
    mat = res.get("material") or {}
    mid = mat.get("material_id")
    eid = meta.get("entry_id") or hit.get("entry_id")
    conv = conventional_from_archive(
        ((res.get("properties") or {}).get("structures") or {})
        .get("structure_conventional") or {})
    if not (eid and conv):
        return None
    sym = mat.get("symmetry") or {}
    return {
        "entry_id": eid, "material_id": mid, "upload_id": meta.get("upload_id"),
        "formula": mat.get("chemical_formula_hill"),
        "elements": sorted(mat.get("elements") or set(conv["symbols"])),
        "symmetry": {k: sym[k] for k in SYMMETRY_KEYS if sym.get(k) is not None},
        "conventional_source": "nomad",
        **conv,
    }


def conventional_from_system(atoms: dict) -> tuple[Optional[dict], str]:
    """run.system.atoms (archive JSON, SI) -> (dict as conventional_from_archive
    plus 'matid_symmetry', "") or (None, reason). Built exactly as NOMAD does
    for bulk (material_ids.py): normalized labels, pbc from atoms.periodic,
    SymmetryAnalyzer with NOMAD's symmetry tolerance, conventional system."""
    from .material_ids import atoms_from_archive_system, symmetry_analyzer

    if atoms.get("positions") is None or atoms.get("lattice_vectors") is None:
        return None, "no lattice vectors or positions in run.system"
    if list(atoms.get("periodic") or []) != [True, True, True]:
        return None, "run.system is not periodic in 3D"
    try:
        a = atoms_from_archive_system(atoms)
        if not len(a) or abs(np.linalg.det(np.asarray(a.cell))) < 1e-8:  # noqa: PLR2004
            return None, "degenerate cell in run.system"
        sa = symmetry_analyzer(a)
        conv = sa.get_conventional_system()
        sym = {
            "space_group_number": sa.get_space_group_number(),
            "space_group_symbol": sa.get_space_group_international_short(),
            "crystal_system": sa.get_crystal_system(),
            "bravais_lattice": sa.get_bravais_lattice(),
            "point_group": sa.get_point_group(),
        }
    except Exception as exc:  # noqa: BLE001  (MatID/ASE fail in many ways)
        return None, f"MatID failed: {type(exc).__name__}: {exc}"[:200]
    ccell = np.asarray(conv.get_cell(), float)
    return {"symbols": list(conv.get_chemical_symbols()), "cell": ccell.tolist(),
            "frac": (np.asarray(conv.get_scaled_positions(wrap=True)) % 1.0).tolist(),
            "cellpar": sorted_cellpar(_cellpar_from_vectors(ccell)),
            "matid_symmetry": {k: v for k, v in sym.items() if v is not None}}, ""


def parse_system_hit(hit: dict) -> tuple[Optional[dict], str]:
    """A SYSTEM_REQUIRED hit -> (source entry record with the conventional cell
    computed by MatID from NOMAD's representative system, ""), or (None,
    reason)."""
    from .material_ids import representative_system

    arch = hit.get("archive") or {}
    meta = arch.get("metadata") or {}
    mat = (arch.get("results") or {}).get("material") or {}
    mid = mat.get("material_id")
    eid = meta.get("entry_id") or hit.get("entry_id")
    if not eid:
        return None, "no entry_id"
    runs = arch.get("run") or []
    system = representative_system((runs[0].get("system") or []) if runs else [])
    if system is None:
        return None, "no run.system"
    conv, reason = conventional_from_system(system.get("atoms") or {})
    if conv is None:
        return None, reason
    sym = mat.get("symmetry") or conv["matid_symmetry"]
    del conv["matid_symmetry"]
    return {
        "entry_id": eid, "material_id": mid, "upload_id": meta.get("upload_id"),
        "formula": mat.get("chemical_formula_hill"),
        "elements": sorted(mat.get("elements") or set(conv["symbols"])),
        "symmetry": {k: sym[k] for k in SYMMETRY_KEYS if sym.get(k) is not None},
        **conv,
    }, ""


def unusable_reason(hit: dict) -> str:
    """Why parse_hit rejected a hit, for the processing log."""
    res = ((hit.get("archive") or {}).get("results") or {})
    structs = ((res.get("properties") or {}).get("structures") or {})
    conv = structs.get("structure_conventional")
    if not conv:
        return ("no structure_conventional (only "
                + (", ".join(sorted(structs)) or "no structures") + ")")
    return "structure_conventional incomplete or degenerate"


def representative_structure_json(e: dict) -> dict:
    """The schema's ``representative_structure`` JSON (Angstrom, fractional)."""
    return {"lattice_vectors": e["cell"],
            "atomic_positions": [{"element": s, "fractional": f}
                                 for s, f in zip(e["symbols"], e["frac"])]}
