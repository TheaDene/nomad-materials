"""Wyckoff sets of the representative conventional cell
(``structure_builder._via_matid``): free parameters, multiplicity, site
symmetry, coordinate template and the evaluated representative position, plus
the sanity checks and the mapping onto the schema's MaterialsWyckoffSet."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

from nomad_materials.data_processing.materials_db.structure_builder import (
    _check_wyckoff_sets,
    _evaluate_coordinate,
    symmetry_and_topology,
)


class Logger:
    def __init__(self):
        self.warnings = []

    def warning(self, event, **kw):
        self.warnings.append(event)

    def __getattr__(self, level):
        return lambda *a, **kw: None


def analyse(atoms):
    """(wyckoff_sets, conventional fractional positions, warnings logged)."""
    log = Logger()
    _, topology, _ = symmetry_and_topology(
        atoms.numbers, atoms.positions, atoms.cell[:], engine='matid', logger=log
    )
    sets = topology['symmetry']['wyckoff_sets']
    return sets, topology['n_atoms'], log.warnings


def by_letter(sets):
    return {(ws['wyckoff_letter'], ws['element']): ws for ws in sets}


def wrapped(p):
    return np.round(np.asarray(p, float) % 1.0, 6) % 1.0


A = 5.43
DIAMOND = bulk('Si', 'diamond', A, cubic=True)
# shifted off the origin: the analysis must find the standard setting itself
DIAMOND_SHIFTED = DIAMOND.copy()
DIAMOND_SHIFTED.positions += [0.3, 1.1, 0.7]
ROCKSALT_SIC = bulk('SiC', 'rocksalt', 4.36)
WURTZITE_SIC = bulk('SiC', 'wurtzite', a=3.08, c=5.04, u=0.375)
# Si on 4f of P6_3/mmc (free z = 1/16)
HEX_CELL = np.array([[3.8, 0, 0], [-1.9, 3.2909, 0], [0, 0, 6.3]])
HEX_FRAC = np.array(
    [
        [1 / 3, 2 / 3, 0.0625],
        [2 / 3, 1 / 3, 0.5625],
        [1 / 3, 2 / 3, 0.4375],
        [2 / 3, 1 / 3, 0.9375],
    ]
)


def hex_si():
    from ase import Atoms

    return Atoms('Si4', scaled_positions=HEX_FRAC, cell=HEX_CELL, pbc=True)


# Fd-3m origin choice 1: 8a = {0,0,0; 3/4,1/4,3/4} + F centring
F_CENTRING = [(0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)]
OC1_8A = {
    tuple(wrapped(np.add(p, t)))
    for p in [(0, 0, 0), (0.75, 0.25, 0.75)]
    for t in F_CENTRING
}


@pytest.mark.parametrize('atoms', [DIAMOND, DIAMOND_SHIFTED], ids=['std', 'shifted'])
def test_diamond_8a_is_in_origin_choice_1(atoms):
    sets, n_atoms, warnings = analyse(atoms)
    (ws,) = sets
    assert (ws['wyckoff_letter'], ws['multiplicity'], n_atoms) == ('a', 8, 8)
    assert ws['site_symmetry'] == '-43m'
    assert not {'x', 'y', 'z'} & set(ws)
    assert tuple(wrapped(ws['position'])) in OC1_8A
    # origin choice 2 would put 8a on 1/8, 3/8, ... coordinates
    assert not any(np.isclose((c * 8) % 2, 1) for c in ws['position'])
    assert warnings == []


def test_rocksalt_sic_4a_4b_are_fixed():
    sets, _, warnings = analyse(ROCKSALT_SIC)
    sites = {ws['wyckoff_letter']: ws for ws in sets}
    assert sorted(sites) == ['a', 'b'] and len(sets) == len(sites)
    a, b = sites['a'], sites['b']
    assert {a['element'], b['element']} == {'C', 'Si'}
    for ws, coords in ((a, '0, 0, 0'), (b, '1/2, 1/2, 1/2')):
        assert (ws['multiplicity'], ws['site_symmetry'], ws['coordinates']) == (
            4,
            'm-3m',
            coords,
        )
        assert not {'x', 'y', 'z'} & set(ws)
    assert a['position'] == pytest.approx([0, 0, 0])
    assert b['position'] == pytest.approx([0.5, 0.5, 0.5])
    assert warnings == []


def test_wurtzite_sic_2b_has_free_z():
    sets, n_atoms, warnings = analyse(WURTZITE_SIC)
    sites = by_letter(sets)
    assert set(sites) == {('b', 'C'), ('b', 'Si')}
    for ws in sites.values():
        assert (ws['multiplicity'], ws['site_symmetry'], ws['coordinates']) == (
            2,
            '3m.',
            '1/3, 2/3, z',
        )
        assert 'x' not in ws and 'y' not in ws
        assert ws['position'] == pytest.approx([1 / 3, 2 / 3, ws['z'] % 1.0], abs=1e-6)
    # the two z differ by u * c (u = 3/8), whichever atom is the origin
    dz = (sites[('b', 'C')]['z'] - sites[('b', 'Si')]['z']) % 1.0
    assert min(dz, 1 - dz) == pytest.approx(0.375, abs=1e-4)
    assert sum(ws['multiplicity'] for ws in sets) == n_atoms
    assert warnings == []


def test_hex_4f_keeps_free_z():
    (ws,) = analyse(hex_si())[0]
    assert (ws['wyckoff_letter'], ws['multiplicity']) == ('f', 4)
    assert ws['coordinates'] == '1/3, 2/3, z'
    assert ws['z'] == pytest.approx(0.0625)
    assert ws['position'] == pytest.approx([1 / 3, 2 / 3, 0.0625])


@pytest.mark.parametrize(
    'atoms',
    [DIAMOND, ROCKSALT_SIC, WURTZITE_SIC, hex_si()],
    ids=['diamond', 'rocksalt', 'wurtzite', 'hex4f'],
)
def test_matid_gives_a_representative_for_every_set(atoms):
    for ws in analyse(atoms)[0]:
        assert ws['coordinates']
        assert np.shape(ws['position']) == (3,)


# --------------------------------------------------------------------------- #
# coordinate template parser
# --------------------------------------------------------------------------- #
FREE = {'x': 0.1, 'y': 0.2, 'z': 0.3}


@pytest.mark.parametrize(
    'template, expected',
    [
        ('x, 2x, z', (0.1, 0.2, 0.3)),
        ('-x+1/2, y, 1/4', (0.4, 0.2, 0.25)),
        ('x-y, -y+3/4, 0', (-0.1, 0.55, 0.0)),
        ('1/3, 2/3, z+1/2', (1 / 3, 2 / 3, 0.8)),
    ],
)
def test_templates_evaluate(template, expected):
    got = [_evaluate_coordinate(c, FREE) for c in template.split(',')]
    assert got == pytest.approx(expected)


@pytest.mark.parametrize(
    'bad', ['', 'x*2', 'x+', '1/', "__import__('os')", 'w', 'xy', 'x++1']
)
def test_malformed_templates_are_rejected(bad):
    with pytest.raises(ValueError):
        _evaluate_coordinate(bad, FREE)


def test_a_missing_free_parameter_is_rejected():
    with pytest.raises(ValueError):
        _evaluate_coordinate('z', {'x': 0.1})


# --------------------------------------------------------------------------- #
# sanity checks
# --------------------------------------------------------------------------- #
CELL2 = np.array([[0, 0, 0], [0.5, 0.5, 0.5]])


def test_checks_pass_for_a_consistent_set():
    log = Logger()
    sets = [
        {'indices': [0], 'multiplicity': 1, 'position': [1.0, 0, -1e-5]},
        {'indices': [1], 'multiplicity': 1, 'position': [0.5, 0.5, 0.5]},
    ]
    _check_wyckoff_sets(sets, CELL2, 221, logger=log)
    assert log.warnings == []


def test_checks_warn_on_bad_multiplicity_and_position():
    log = Logger()
    sets = [
        {'indices': [0], 'multiplicity': 2, 'position': [0.25, 0, 0]},
        {'indices': [1], 'multiplicity': 1, 'position': [0.5, 0.5, 0.5]},
    ]
    _check_wyckoff_sets(sets, CELL2, 221, logger=log)
    assert log.warnings == [
        'Wyckoff multiplicities do not add up to the atom count',
        'Wyckoff position matches no atom of its set',
    ]


# --------------------------------------------------------------------------- #
# schema mapping
# --------------------------------------------------------------------------- #
def test_the_schema_section_takes_the_fields():
    from nomad_materials.data_processing.materials_db.entries import (
        wyckoff_positions,
        wyckoff_positions_section,
    )
    from nomad_materials.schema_packages.materials_schema import MaterialsEntry

    entry = MaterialsEntry()
    entry.wyckoff_positions = wyckoff_positions_section(
        wyckoff_positions(analyse(WURTZITE_SIC)[0]))
    # one repeated sub-section row per set (the GUI's Wyckoff table)
    rows = entry.m_to_dict()['wyckoff_positions']
    assert [r['label'] for r in rows] == ['2b', '2b']
    for row in rows:
        assert set(row) == {
            'wyckoff_letter',
            'element',
            'indices',
            'multiplicity',
            'site_symmetry',
            'coordinates',
            'z',
            'position',
            'label',
        }
        # z rounded to 3 decimals for display, position at full precision
        assert row['z'] == round(row['z'], 3)
        assert row['position'][2] == pytest.approx(row['z'] % 1.0, abs=5e-4)


def test_fixed_sites_map_without_free_parameters():
    from nomad_materials.data_processing.materials_db.entries import wyckoff_positions

    rows = wyckoff_positions(analyse(ROCKSALT_SIC)[0])
    assert sorted(r['label'] for r in rows) == ['4a', '4b']
    assert all(not {'x', 'y', 'z'} & set(r) for r in rows)


def test_spglib_fallback_sets_still_get_a_label():
    from nomad_materials.data_processing.materials_db.entries import wyckoff_positions

    (row,) = wyckoff_positions(
        [{'wyckoff_letter': 'a', 'element': 'Si', 'indices': list(range(8))}]
    )
    assert row == {
        'wyckoff_letter': 'a',
        'element': 'Si',
        'indices': list(range(8)),
        'label': '8a',
    }


# --------------------------------------------------------------------------- #
# displayed vs parent symmetry tolerance
# --------------------------------------------------------------------------- #
def test_strained_diamond_is_r3m_with_fd3m_parent():
    """Diamond compressed 5% along [111] (as one Si material of the test set):
    R-3m at NOMAD's 0.1 A, the Fd-3m parent only at the loose 0.4 A."""
    n = np.ones(3) / np.sqrt(3)
    strained = DIAMOND.copy()
    strained.set_cell(
        DIAMOND.cell[:] @ (np.eye(3) - 0.05 * np.outer(n, n)), scale_atoms=True
    )
    log = Logger()
    sym, topology, _ = symmetry_and_topology(
        strained.numbers,
        strained.positions,
        strained.cell[:],
        engine='matid',
        logger=log,
    )
    assert (sym['space_group_number'], sym['crystal_system']) == (166, 'trigonal')
    assert (
        sym['parent_space_group_number'],
        sym['parent_space_group_symbol'],
        sym['parent_crystal_system'],
    ) == (227, 'Fd-3m', 'cubic')
    # the conventional cell is the hexagonal R-3m one (6 atoms), not cubic
    assert (topology['n_atoms'],) == (6,)
    assert log.warnings == []


def test_undistorted_structures_have_their_own_parent():
    sym, _, _ = symmetry_and_topology(
        ROCKSALT_SIC.numbers,
        ROCKSALT_SIC.positions,
        ROCKSALT_SIC.cell[:],
        engine='matid',
    )
    assert (sym['space_group_number'], sym['parent_space_group_number']) == (225, 225)
