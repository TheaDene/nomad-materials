"""Checks of a resolved structure (conventional cell, symmetry, Wyckoff sets),
shared by MaterialsEntry.normalize and the entries step of the action (which
counts them in result.json). Plain numpy/ase: no NOMAD, no MatID."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

MIN_SPACE_GROUP, MAX_SPACE_GROUP = 1, 230


def check_structure(labels: Sequence[str], lattice_vectors_angstrom,  # noqa: PLR0912 - one step-by-step procedure
                    space_group_number, wyckoff_sets: Sequence[dict],
                    formula: str | None = None) -> list[str]:
    """Why the structure is not consistent (empty: it is).

    labels                  element of every atom of the conventional cell
    lattice_vectors_angstrom 3x3
    space_group_number      must be in 1..230
    wyckoff_sets            [{wyckoff_letter, element, indices}]: every atom
                            in exactly one set, of the set's element
    formula                 the entry's formula: same reduced composition
    """
    from ase.data import chemical_symbols
    from ase.formula import Formula

    problems = []
    labels = list(labels or [])
    n = len(labels)
    if n == 0:
        problems.append('no atoms')
    try:
        cell = np.asarray(lattice_vectors_angstrom, dtype=float)
        if cell.shape != (3, 3) or abs(np.linalg.det(cell)) < 1e-8:  # noqa: PLR2004
            problems.append('degenerate cell')
    except (TypeError, ValueError):
        problems.append('no cell')
    sg = space_group_number
    in_range = isinstance(sg, (int, np.integer)) and (
        MIN_SPACE_GROUP <= sg <= MAX_SPACE_GROUP)
    if not in_range:
        problems.append(f'space group number {sg!r} not in 1..230')
    unknown = sorted({x for x in labels if x not in chemical_symbols[1:]})
    if unknown:
        problems.append(f'unknown elements {unknown}')
    seen = []
    for ws in wyckoff_sets or []:
        idx = [int(i) for i in (ws.get('indices') if ws.get('indices') is not None
                                else [])]
        letter, element = ws.get('wyckoff_letter'), ws.get('element')
        if any(not 0 <= i < n for i in idx):
            problems.append(f'Wyckoff set {letter} has indices outside 0..{n - 1}')
        elif any(labels[i] != element for i in idx):
            problems.append(f'Wyckoff set {letter} ({element}) holds other elements')
        seen += idx
    if not wyckoff_sets:
        problems.append('no Wyckoff sets')
    elif sorted(seen) != list(range(n)):
        problems.append('Wyckoff sets do not cover every atom exactly once')
    if formula and n and not unknown:
        try:
            cell_formula = Formula(''.join(labels)).reduce()[0]
            if Formula(formula).reduce()[0] != cell_formula:
                problems.append(f'cell composition {cell_formula} does not match '
                                f'formula {formula}')
        except (ValueError, KeyError) as exc:
            problems.append(f'formula {formula!r} not comparable ({exc})')
    return problems


def problem_category(problem: str) -> str:
    """Countable form of a problem (indices, elements and formulas cut off)."""
    for prefix in ('space group number', 'unknown elements', 'cell composition',
                   'formula'):
        if problem.startswith(prefix):
            return prefix
    if problem.startswith('Wyckoff set ') and 'outside' in problem:
        return 'Wyckoff indices outside the cell'
    if problem.startswith('Wyckoff set ') and 'other elements' in problem:
        return 'Wyckoff set holds other elements'
    return problem
