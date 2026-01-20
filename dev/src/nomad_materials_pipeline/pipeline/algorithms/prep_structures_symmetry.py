#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import spglib

from ase import Atoms
from ase.geometry import cellpar_to_cell, cell_to_cellpar

from matid import SymmetryAnalyzer

M_TO_ANG = 1.0e10  # meters -> Å


def safe_cell_volume_A3(cell_A: np.ndarray) -> float:
    # cell vectors as rows
    a, b, c = cell_A
    return float(abs(np.dot(a, np.cross(b, c))))


def lengths_A(cell_A: np.ndarray) -> tuple[float, float, float]:
    a, b, c = cell_A
    return float(np.linalg.norm(a)), float(np.linalg.norm(b)), float(np.linalg.norm(c))


def vacuum_ratio_from_lengths(a: float, b: float, c: float) -> float:
    # crude but robust for vacuum-detection: max/min ratio of cell lengths
    mn = min(a, b, c)
    mx = max(a, b, c)
    if mn <= 1e-12:
        return float("inf")
    return mx / mn


def formula_from_symbols(symbols: list[str]) -> str | None:
    if not symbols:
        return None
    return Atoms(symbols=symbols).get_chemical_formula()

def reduced_formula_from_symbols(symbols: list[str]) -> str | None:
    if not symbols:
        return None
    return Atoms(symbols=symbols).get_chemical_formula(empirical=True)


def to_atoms(rec: dict) -> Atoms:
    symbols = rec["atoms_labels"]
    pos_m = np.asarray(rec["atoms_positions"], dtype=float)
    cell_m = np.asarray(rec["lattice_vectors"], dtype=float)
    pbc = rec.get("periodic", [True, True, True])

    pos_A = pos_m * M_TO_ANG
    cell_A = cell_m * M_TO_ANG

    return Atoms(symbols=symbols, positions=pos_A, cell=cell_A, pbc=pbc)


def _atoms_to_spglib_cell(atoms: Atoms):
    lattice = np.asarray(atoms.get_cell(), dtype=float)
    positions = np.asarray(atoms.get_scaled_positions(wrap=True), dtype=float)
    numbers = np.asarray(atoms.get_atomic_numbers(), dtype=int)
    return (lattice, positions, numbers)

def standard_conventional_cell(atoms: Atoms, symprec: float = 1e-1, angle_tolerance: float = -1.0) -> dict | None:
    """
    Return a standardized conventional cell (spglib) plus lattice parameters.
    Works for any Bravais system (not only cubic).
    """
    cell = _atoms_to_spglib_cell(atoms)

    std = spglib.standardize_cell(
        cell,
        to_primitive=False,
        no_idealize=False,
        symprec=symprec,
        angle_tolerance=angle_tolerance,
    )
    if std is None:
        return None

    lat, pos_frac, numbers = std
    lat = np.asarray(lat, dtype=float)
    pos_frac = np.asarray(pos_frac, dtype=float)

    # lattice parameters from the standardized cell
    cellpar = cell_to_cellpar(lat)  # [a,b,c, alpha,beta,gamma]
    a, b, c, alpha, beta, gamma = [float(x) for x in cellpar]

    return {
        "cell_A": lat.tolist(),
        "cellpar": {
            "a": a, "b": b, "c": c,
            "alpha": alpha, "beta": beta, "gamma": gamma,
        },
        "n_atoms": int(len(numbers)),
        "positions_fractional": pos_frac.tolist(),
        "atomic_numbers": numbers.tolist(),
    }


def analyze_symmetry(atoms: Atoms, tol: float) -> dict:
    symm = SymmetryAnalyzer(atoms, symmetry_tol=tol)
    return {
        "space_group": {
            "number": int(symm.get_space_group_number()),
            "symbol": symm.get_space_group_international_short(),
        },
        "hall_number": int(symm.get_hall_number()),
        "hall_symbol": symm.get_hall_symbol(),
        "crystal_system": symm.get_crystal_system(),
        "bravais_lattice": symm.get_bravais_lattice(),
        "point_group": symm.get_point_group(),
        "is_chiral": bool(symm.get_is_chiral()),
        "wyckoff_letters": {
            "original": symm.get_wyckoff_letters_original().tolist(),
            "primitive": symm.get_wyckoff_letters_primitive().tolist(),
            "conventional": symm.get_wyckoff_letters_conventional().tolist(),
        },
        "equivalent_atoms": {
            "original": symm.get_equivalent_atoms_original().tolist(),
            "primitive": symm.get_equivalent_atoms_primitive().tolist(),
            "conventional": symm.get_equivalent_atoms_conventional().tolist(),
        },
    }


def should_keep(
    rec: dict,
    n_atoms: int,
    periodic: list[bool],
    volume_per_atom_A3: float,
    vacuum_ratio: float,
    *,
    max_atoms: int,
    vpa_min: float,
    vpa_max: float,
    max_vacuum_ratio: float,
) -> tuple[bool, str | None]:
    if not periodic or len(periodic) != 3 or not all(bool(x) for x in periodic):
        return False, "non-3D-periodic"

    if n_atoms <= 0:
        return False, "no-atoms"

    if n_atoms > max_atoms:
        return False, f"too-many-atoms>{max_atoms}"

    if not np.isfinite(volume_per_atom_A3) or volume_per_atom_A3 <= 0:
        return False, "invalid-volume"

    if volume_per_atom_A3 < vpa_min:
        return False, f"volume-per-atom-too-small<{vpa_min:.3g}A3"

    if volume_per_atom_A3 > vpa_max:
        return False, f"volume-per-atom-too-large>{vpa_max:.3g}A3"

    # slab-ish heuristic (vacuum-like) — only a heuristic, not a theorem
    if vacuum_ratio > max_vacuum_ratio:
        return False, f"slab-like-vacuum-ratio>{max_vacuum_ratio:.2f}"

    return True, None


def process(in_path: Path, out_path: Path, tol: float, max_atoms: int, vpa_min: float, vpa_max: float, max_vacuum_ratio: float):
    n = 0
    kept = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            n += 1
            rec = json.loads(line)

            # basic derived fields
            symbols = rec.get("atoms_labels") or []
            n_atoms = len(symbols)
            elements = sorted(set(symbols))
            periodic = rec.get("periodic", [True, True, True])

            rec["n_atoms"] = n_atoms
            rec["elements"] = elements
            rec["formula"] = formula_from_symbols(symbols)
            rec["reduced_formula"] = reduced_formula_from_symbols(symbols)


            # geometry (Å)
            try:
                cell_A = np.asarray(rec["lattice_vectors"], dtype=float) * M_TO_ANG
                pos_A = np.asarray(rec["atoms_positions"], dtype=float) * M_TO_ANG
                rec["cell_A"] = cell_A.tolist()
                rec["pos_A"] = pos_A.tolist()

                vol_A3 = safe_cell_volume_A3(cell_A)
                rec["volume_A3"] = vol_A3
                rec["volume_per_atom_A3"] = vol_A3 / max(n_atoms, 1)

                a, b, c = lengths_A(cell_A)
                rec["cell_lengths_A"] = [a, b, c]

                vac_ratio = vacuum_ratio_from_lengths(a, b, c)
                rec["vacuum_ratio"] = vac_ratio
                rec["is_slab_like"] = bool(vac_ratio > max_vacuum_ratio)
            except Exception as exc:
                rec["keep"] = False
                rec["drop_reason"] = f"geometry-error:{exc}"
                rec["symmetry"] = None
                fout.write(json.dumps(rec) + "\n")
                continue

            keep, reason = should_keep(
                rec,
                n_atoms=n_atoms,
                periodic=periodic,
                volume_per_atom_A3=rec["volume_per_atom_A3"],
                vacuum_ratio=rec["vacuum_ratio"],
                max_atoms=max_atoms,
                vpa_min=vpa_min,
                vpa_max=vpa_max,
                max_vacuum_ratio=max_vacuum_ratio,
            )
            rec["keep"] = keep
            rec["drop_reason"] = reason

            # symmetry only if kept
            if keep:
                try:
                    atoms = to_atoms(rec)
                    sym = analyze_symmetry(atoms, tol)
                    conv = standard_conventional_cell(atoms, symprec=tol)
                    rec["standard_conventional"] = conv

                    rec["symmetry"] = sym
                    rec["space_group_number"] = sym["space_group"]["number"]
                    rec["space_group_symbol"] = sym["space_group"]["symbol"]
                    rec["bravais_lattice"] = sym["bravais_lattice"]
                    rec["crystal_system"] = sym["crystal_system"]
                    kept += 1
                except Exception as exc:
                    # keep record but mark symmetry failure
                    rec["symmetry"] = None
                    rec["symmetry_error"] = str(exc)

            fout.write(json.dumps(rec) + "\n")

    print(f"Processed {n} records -> kept {kept} (symmetry attempted for kept). Output: {out_path}")
