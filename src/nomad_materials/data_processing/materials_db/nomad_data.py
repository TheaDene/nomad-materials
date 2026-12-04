"""
What the pipeline reads from NOMAD, and how: ONE archive read per entry
(``ARCHIVE_REQUIRED``), no computation at fetch time. Both structures come
from ``results.material.topology``, selected by label (not by index):

  "original"            (expected at topology[0]) NOMAD's representative
                        system (atoms_ref -> the run[0].system flagged
                        is_representative): MatID's input
  "conventional cell"   (expected at topology[-1]) NOMAD's conventional cell:
                        atoms, and symmetry with wyckoff_sets

plus run[0].system[-1] (its atoms and is_representative flag) in the SAME
request, results.material.symmetry (compared with the conventional cell's,
reported when they disagree; not resolved), material_id, formula and
elements. A label found elsewhere than expected is flagged and logged.

The original's atoms: inline, or behind atoms_ref when the hit holds the
referenced system, else run[0].system[-1] when it is flagged
is_representative (the original IS that system). A request cannot ask for
"the flagged system": with run[0].system[-1] in the template the API also no
longer places a resolved atoms_ref at its index, so atoms_ref is read as the
plain reference string.

Entries without a topology (NOMAD 1.0.0) take the atoms of
run[0].system[-1] when it is flagged is_representative or carries no flag;
flagged False means the representative system is another one, which one
request cannot fetch (a failure).

Structure of an entry (``resolve_structure``, at compute time):

  conventional cell with atoms AND symmetry.wyckoff_sets
      -> cell, symmetry and Wyckoff sets from it     structure_source 'archive'
  otherwise, an "original" with atoms
      -> MatID SymmetryAnalyzer on the original:    structure_source 'matid'
         cell, symmetry AND Wyckoff sets all from MatID (never mixed)
  neither
      -> no structure (a failure; the entry is skipped)

NOMAD stores SI units (m, rad); everything here is converted to Angstrom and
degrees, the units the offline scripts and the schema JSON use.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

M_TO_ANGSTROM = 1e10

# what fetch_* store per entry; cached fetches of another version are fetched
# again
FETCH_VERSION = 4

ORIGINAL, CONVENTIONAL = "original", "conventional cell"
ATOMS_REQUIRED = {"lattice_vectors": "*", "positions": "*", "labels": "*",
                  "species": "*", "periodic": "*"}

# `required` of POST /entries/archive/query: everything the pipeline reads of
# an entry, in one request
ARCHIVE_REQUIRED = {
    "metadata": {"entry_id": "*", "upload_id": "*"},
    "results": {
        "material": {
            "material_id": "*",
            "chemical_formula_hill": "*",
            "elements": "*",
            "symmetry": "*",
            "topology": {"label": "*", "atoms": ATOMS_REQUIRED,
                         "atoms_ref": "*", "symmetry": "*"},
        },
    },
    # the last system of run[0] only, with its flag: the original's atoms
    # (when it is the representative system) and the input of entries
    # without a topology
    "run[0]": {"system[-1]": {"is_representative": "*", "atoms": ATOMS_REQUIRED}},
}

STRUCTURE_SOURCES = ("archive", "matid")

SYMMETRY_KEYS = ("space_group_symbol", "space_group_number", "crystal_system",
                 "bravais_lattice", "structure_name", "prototype_formula",
                 "prototype_aflow_id", "strukturbericht_designation", "point_group",
                 # names in results.material.topology[].symmetry
                 "prototype_name", "prototype_label_aflow")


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


def conventional_from_topology(atoms: dict) -> Optional[dict]:
    """The conventional cell's topology atoms (SI) -> {symbols, cell [A],
    frac, cellpar [A, deg]}, or None if incomplete or degenerate."""
    try:
        cell = np.asarray(atoms["lattice_vectors"], float) * M_TO_ANGSTROM
        cart = np.asarray(atoms["positions"], float) * M_TO_ANGSTROM
        if atoms.get("labels"):
            symbols = list(atoms["labels"])
        else:
            from ase.data import chemical_symbols
            symbols = [chemical_symbols[int(z)] for z in atoms["species"]]
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if cell.shape != (3, 3) or len(cart) != len(symbols) or not symbols:
        return None
    if abs(np.linalg.det(cell)) < 1e-8:  # noqa: PLR2004
        return None
    frac = np.linalg.solve(cell.T, cart.T).T % 1.0
    return {"symbols": symbols, "cell": cell.tolist(), "frac": frac.tolist(),
            "cellpar": sorted_cellpar(_cellpar_from_vectors(cell))}


def follow_reference(archive: dict, ref) -> Optional[dict]:
    """The node an in-archive reference ('/run/0/system/15/atoms' or
    '#/run/...') points to in a hit's archive, or None (other archive, not
    resolved, missing)."""
    if isinstance(ref, dict):
        return ref
    if not isinstance(ref, str) or not ref.startswith(("/", "#/")):
        return None
    node = archive
    for part in ref.lstrip("#").strip("/").split("/"):
        try:
            node = node[int(part)] if isinstance(node, list) else node[part]
        except (KeyError, IndexError, ValueError, TypeError):
            return None
        if node is None:
            return None
    return node if isinstance(node, dict) else None


def topology_entry(topology: list, label: str) -> tuple[Optional[dict], Optional[int]]:
    """(entry, index) of the first topology entry with ``label``."""
    for i, t in enumerate(topology or []):
        if isinstance(t, dict) and t.get("label") == label:
            return t, i
    return None, None


def topology_atoms(archive: dict, entry: Optional[dict]) -> Optional[dict]:
    """The atoms of a topology entry: inline, or behind atoms_ref when the
    hit holds the referenced system."""
    if not entry:
        return None
    atoms = entry.get("atoms") or follow_reference(archive, entry.get("atoms_ref"))
    if not atoms or atoms.get("positions") is None:
        return None
    return atoms


def last_system(archive: dict) -> tuple[Optional[dict], Optional[bool]]:
    """(atoms, is_representative) of run[0].system[-1] in an ARCHIVE_REQUIRED
    hit (the template returns that one system); (None, None) without."""
    runs = archive.get("run") or []
    systems = [x for x in ((runs[0] or {}).get("system") or [])
               if isinstance(x, dict)] if runs else []
    if not systems:
        return None, None
    atoms = systems[-1].get("atoms") or None
    if atoms is not None and atoms.get("positions") is None:
        atoms = None
    return atoms, systems[-1].get("is_representative")


def archive_material_id(hit: dict) -> Optional[str]:
    """results.material.material_id as written in the archive (may be None,
    and may differ from the material_id the search index has for the entry)."""
    return ((((hit.get("archive") or {}).get("results") or {}).get("material") or {})
            .get("material_id"))


def wyckoff_entry(letter, element, indices, x=None, y=None, z=None) -> dict:
    """One Wyckoff set as the pipeline stores it (archive and MatID alike):
    letter, element, atom indices in the conventional cell, and the free
    parameters (fractional) where the site has them."""
    if isinstance(element, (int, np.integer)):
        from ase.data import chemical_symbols
        element = chemical_symbols[int(element)]
    entry = {"wyckoff_letter": letter, "element": element,
             "indices": [int(i) for i in (indices if indices is not None else [])]}
    for name, value in (("x", x), ("y", y), ("z", z)):
        if value is not None:
            entry[name] = round(float(value), 8)
    return entry


def wyckoff_sets_from_archive(sets) -> Optional[list[dict]]:
    """The conventional cell's symmetry.wyckoff_sets -> list of wyckoff_entry, or None
    when there are none or one has no letter."""
    out = []
    for ws in sets or []:
        if not isinstance(ws, dict) or not ws.get("wyckoff_letter"):
            return None
        out.append(wyckoff_entry(ws["wyckoff_letter"], ws.get("element"),
                                 ws.get("indices"), ws.get("x"), ws.get("y"),
                                 ws.get("z")))
    return out or None


def _space_group(sym: dict | None):
    sym = sym or {}
    return sym.get("space_group_number"), sym.get("space_group_symbol")


def space_groups_differ(a: dict, b: dict) -> bool:
    """Space group number or symbol differ (only fields both have)."""
    return any(x is not None and y is not None and x != y
               for x, y in zip(_space_group(a), _space_group(b)))


def parse_hit(hit: dict) -> Optional[dict]:
    """One ARCHIVE_REQUIRED hit -> the fetched entry (no computation), or None
    without an entry_id. ``material_id`` is the ARCHIVE's (None if missing);
    the pipeline groups entries by the material_id they were queried for.

    With a conventional cell that has atoms and Wyckoff sets:
    ``archive_structure`` (cell in Angstrom, its symmetry, Wyckoff sets).
    Otherwise ``missing`` (what the conventional cell lacks),
    ``original_atoms`` (SI) and ``matid_input`` (where they come from), or
    ``no_structure`` (why there is no MatID input). Also ``topology_labels``;
    ``topology_order_unexpected`` when "original" is not first or
    "conventional cell" not last; ``symmetry_disagreement`` when
    results.material.symmetry and the conventional cell's differ in space
    group number or symbol."""
    arch = hit.get("archive") or {}
    meta = arch.get("metadata") or {}
    mat = (arch.get("results") or {}).get("material") or {}
    eid = meta.get("entry_id") or hit.get("entry_id")
    if not eid:
        return None
    topology = [t for t in (mat.get("topology") or []) if isinstance(t, dict)]
    labels = [t.get("label") for t in topology]
    conv, ci = topology_entry(topology, CONVENTIONAL)
    orig, oi = topology_entry(topology, ORIGINAL)
    rec = {"entry_id": eid, "material_id": mat.get("material_id"),
           "upload_id": meta.get("upload_id"),
           "formula": mat.get("chemical_formula_hill"),
           "elements": sorted(mat.get("elements") or []),
           "topology_labels": labels, "fetch_version": FETCH_VERSION}
    unexpected = []
    if oi is not None and oi != 0:
        unexpected.append(f"{ORIGINAL!r} at [{oi}]")
    if ci is not None and ci != len(topology) - 1:
        unexpected.append(f"{CONVENTIONAL!r} at [{ci}]")
    if unexpected:
        rec["topology_order_unexpected"] = unexpected

    conv_sym = (conv or {}).get("symmetry") or {}
    if conv and mat.get("symmetry") and conv_sym \
            and space_groups_differ(mat["symmetry"], conv_sym):
        rec["symmetry_disagreement"] = {
            "material": list(_space_group(mat["symmetry"])),
            "conventional_cell": list(_space_group(conv_sym))}

    cell = conventional_from_topology(topology_atoms(arch, conv) or {}) if conv else None
    wyckoff = wyckoff_sets_from_archive(conv_sym.get("wyckoff_sets"))
    if cell and wyckoff:
        rec["archive_structure"] = {
            **cell, "symmetry": {k: conv_sym[k] for k in SYMMETRY_KEYS
                                 if conv_sym.get(k) is not None},
            "wyckoff_sets": wyckoff}
    else:
        rec["missing"] = ([CONVENTIONAL] if conv is None else
                          (["conventional cell atoms"] if not cell else [])
                          + ([] if wyckoff else ["conventional cell wyckoff_sets"]))
        rec.update(_matid_input(arch, topology, orig, rec["missing"]))
    return rec


def _matid_input(arch: dict, topology: list, orig: Optional[dict], missing) -> dict:
    """{original_atoms, matid_input} or {no_structure: reason}."""
    last_atoms, flag = last_system(arch)
    lacks = ", ".join(missing)
    if topology:
        if orig is None:
            return {"no_structure": f"no structure: topology lacks {lacks} and has "
                                    "no original structure"}
        atoms = topology_atoms(arch, orig)
        if atoms is not None:
            return {"original_atoms": atoms, "matid_input": "topology original"}
        if last_atoms is not None and flag is True:
            return {"original_atoms": last_atoms,
                    "matid_input": "topology original (run[0].system[-1], "
                                   "is_representative)"}
        return {"no_structure": f"no structure: topology lacks {lacks}; the "
                                "original is not run[0].system[-1] (not flagged "
                                "is_representative) and was not fetched"}
    # no topology at all (NOMAD 1.0.0)
    if last_atoms is None:
        return {"no_structure": "no structure: no topology and no "
                                "run[0].system[-1].atoms"}
    if flag is False:
        return {"no_structure": "no structure: no topology, and run[0].system[-1] "
                                "is not the representative system (another one is "
                                "flagged; not fetched)"}
    return {"original_atoms": last_atoms,
            "matid_input": "run[0].system[-1]" + (" (is_representative)"
                                                   if flag else " (no flag)")}


def matid_structure(atoms: dict) -> tuple[Optional[dict], str]:
    """The original structure's atoms (archive JSON, SI) -> ({symbols, cell,
    frac, cellpar, symmetry, wyckoff_sets}, "") all from MatID, or (None,
    reason).
    Built as NOMAD does for bulk (material_ids.py): normalized labels, pbc
    from atoms.periodic, SymmetryAnalyzer with NOMAD's symmetry tolerance,
    conventional system."""
    from .material_ids import atoms_from_archive_system, symmetry_analyzer

    if atoms.get("positions") is None or atoms.get("lattice_vectors") is None:
        return None, "MatID: original structure has no lattice vectors or positions"
    if list(atoms.get("periodic") or []) != [True, True, True]:
        return None, "MatID: original structure is not periodic in 3D"
    try:
        a = atoms_from_archive_system(atoms)
        if not len(a) or abs(np.linalg.det(np.asarray(a.cell))) < 1e-8:  # noqa: PLR2004
            return None, "MatID: original structure has a degenerate cell"
        sa = symmetry_analyzer(a)
        conv = sa.get_conventional_system()
        sym = {
            "space_group_number": sa.get_space_group_number(),
            "space_group_symbol": sa.get_space_group_international_short(),
            "crystal_system": sa.get_crystal_system(),
            "bravais_lattice": sa.get_bravais_lattice(),
            "point_group": sa.get_point_group(),
        }
        wyckoff = [wyckoff_entry(ws.wyckoff_letter, ws.element, ws.indices,
                                 getattr(ws, "x", None), getattr(ws, "y", None),
                                 getattr(ws, "z", None))
                   for ws in sa.get_wyckoff_sets_conventional(return_parameters=True)]
    except Exception as exc:  # noqa: BLE001  (MatID/ASE fail in many ways)
        return None, f"MatID failed: {type(exc).__name__}: {exc}"[:200]
    ccell = np.asarray(conv.get_cell(), float)
    return {"symbols": list(conv.get_chemical_symbols()), "cell": ccell.tolist(),
            "frac": (np.asarray(conv.get_scaled_positions(wrap=True)) % 1.0).tolist(),
            "cellpar": sorted_cellpar(_cellpar_from_vectors(ccell)),
            "symmetry": {k: (v.item() if hasattr(v, "item") else v)
                         for k, v in sym.items() if v is not None},
            "wyckoff_sets": wyckoff}, ""


def resolve_structure(fetched: dict, method: str = "") -> tuple[Optional[dict], str]:
    """The entry for the representative selection from a fetched entry
    (parse_hit): cell, symmetry and Wyckoff sets from the conventional cell
    if it has atoms and Wyckoff sets, else all from MatID on the original
    structure; or (None, reason). ``method`` (material_ids.cell_method) is
    stored with MatID structures."""
    base = {k: fetched.get(k) for k in ("entry_id", "material_id", "upload_id",
                                        "formula")}
    if fetched.get("archive_structure"):
        s, source = fetched["archive_structure"], "archive"
    else:
        atoms = fetched.get("original_atoms")
        if not atoms:
            return None, fetched.get("no_structure") or "no structure"
        s, reason = matid_structure(atoms)
        if s is None:
            return None, reason
        source = "matid"
    entry = {**base,
             "elements": sorted(fetched.get("elements") or set(s["symbols"])),
             "symbols": s["symbols"], "cell": s["cell"], "frac": s["frac"],
             "cellpar": s["cellpar"], "symmetry": s["symmetry"],
             "wyckoff_sets": s["wyckoff_sets"], "structure_source": source,
             # older name of the same, kept for records and timing
             "conventional_source": "nomad" if source == "archive" else "matid"}
    if source == "matid":
        entry.update(matid_method=method, matid_input=fetched.get("matid_input"))
    return entry, ""


def representative_structure_json(e: dict) -> dict:
    """The schema's ``representative_structure`` JSON (Angstrom, fractional)."""
    return {"lattice_vectors": e["cell"],
            "atomic_positions": [{"element": s, "fractional": f}
                                 for s, f in zip(e["symbols"], e["frac"])]}
