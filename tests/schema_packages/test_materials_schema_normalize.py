"""MaterialsEntry.normalize: checks the resolved structure in the data
section (problems into resolved_structure.check_problems, one warning) and
copies into NOMAD's results section exactly results.material.elements and
one topology node (results.material.topology[0], NOMAD's Material card);
never material_id, results.method, material-level symmetry or formulas;
never runs MatID or spglib, computes nothing. Everything in SI units."""

import logging

import numpy as np
import pytest
from nomad.datamodel.datamodel import EntryArchive
from nomad.units import ureg

from nomad_materials.data_processing.materials_db.entries import (
    ROW_FILL,
    topology_node_values,
)
from nomad_materials.schema_packages.materials_schema import (
    MaterialsEntry,
    ResolvedStructure,
    ResolvedWyckoffSets,
    table_columns,
)

A = 5.43
DIAMOND = [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0],
           [0.25, 0.25, 0.25], [0.25, 0.75, 0.75], [0.75, 0.25, 0.75],
           [0.75, 0.75, 0.25]]


def resolved(**change):
    values = dict(structure_source='archive',
                  lattice_vectors=np.eye(3) * A * ureg.angstrom,
                  labels=['Si'] * 8, scaled_positions=DIAMOND,
                  space_group_number=227, space_group_symbol='Fd-3m',
                  crystal_system='cubic', bravais_lattice='cF',
                  prototype_name='diamond')
    sets = change.pop('wyckoff_sets', [dict(wyckoff_letter='a', element='Si',
                                            indices=list(range(8)), x=0.125)])
    values.update(change)
    # what build_entries computes for the topology node, from the final cell
    # (a test may override single values, or drop them with None)
    node = topology_node_values(
        values['labels'], values['lattice_vectors'].to('angstrom').magnitude,
        values['scaled_positions'])
    for key, value in node.items():
        values.setdefault(key, value)
    values = {k: v for k, v in values.items() if v is not None}
    rs = ResolvedStructure(**values)
    if sets:
        rs.wyckoff_sets = ResolvedWyckoffSets(**table_columns(
            sets, ('wyckoff_letter', 'element', 'indices', 'x', 'y', 'z'), ROW_FILL))
    return rs


class Logger:
    def __init__(self):
        self.warnings = []

    def warning(self, msg, *args, **kw):
        self.warnings.append(msg)

    def __getattr__(self, name):
        return lambda *a, **k: None


def forbid_symmetry_analysis(monkeypatch):
    """Any MatID or spglib call fails the test."""
    import matid
    import spglib

    def forbidden(*a, **k):
        raise AssertionError('normalize ran a symmetry analysis')

    monkeypatch.setattr(matid.SymmetryAnalyzer, '__init__', forbidden)
    monkeypatch.setattr(spglib, 'get_symmetry_dataset', forbidden)


@pytest.fixture(autouse=True)
def no_symmetry_analysis(monkeypatch):
    forbid_symmetry_analysis(monkeypatch)


ONLY_ELEMENTS = {'material': {'elements': ['Si']}}
NODE_KEYS = {'system_id', 'label', 'structural_type', 'atoms', 'symmetry', 'cell',
             'chemical_formula_hill', 'chemical_formula_iupac', 'n_atoms',
             'elements'}


def assert_elements_and_one_node(archive, elements=('Si',)):
    """results holds exactly the elements and one topology node."""
    content = results_content(archive)
    assert set(content) == {'material'}               # no method, no properties
    material = content['material']
    assert set(material) == {'elements', 'topology'}  # no material_id, symmetry,
    assert material['elements'] == list(elements)     # formulas at material level
    (node,) = material['topology']
    assert set(node) == NODE_KEYS
    assert node['elements'] == list(elements)         # the card's Composition tab
    assert (node['system_id'], node['label'], node['structural_type']) == (
        'results/material/topology/0', 'conventional cell', 'bulk')
    assert set(node['atoms']) == {'positions', 'lattice_vectors', 'periodic',
                                  'species', 'labels'}
    assert node['atoms']['periodic'] == [True, True, True]
    assert set(node['cell']) == {'a', 'b', 'c', 'alpha', 'beta', 'gamma', 'volume'}
    return node


def normalize(rs, formula='Si', elements=('Si',)):
    entry = MaterialsEntry(formula=formula, material_id='material-1',
                           resolved_structure=rs)
    if elements is not None:
        entry.elements = list(elements)
    archive = EntryArchive(data=entry)
    log = Logger()
    entry.normalize(archive, log)
    return archive, log


def results_content(archive):
    return archive.results.m_to_dict() if archive.results is not None else {}


def test_valid_structure_passes_and_only_the_elements_go_into_results():
    archive, log = normalize(resolved())
    rs = archive.data.resolved_structure
    assert rs.check_problems is None and log.warnings == []
    node = assert_elements_and_one_node(archive)
    assert (node['chemical_formula_hill'], node['chemical_formula_iupac'],
            node['n_atoms']) == ('Si8', 'Si', 8)
    assert node['atoms']['species'] == [14] * 8
    assert node['atoms']['labels'] == ['Si'] * 8
    # the resolved values stay as they were stored
    assert (rs.space_group_number, rs.prototype_name) == (227, 'diamond')
    assert rs.wyckoff_sets.x[0] == 0.125


def test_cell_is_stored_in_metres():
    archive, _ = normalize(resolved())
    stored = archive.data.m_to_dict()['resolved_structure']['lattice_vectors']
    np.testing.assert_allclose(stored, np.eye(3) * A * 1e-10, rtol=1e-12)
    rs = archive.data.resolved_structure
    assert rs.lattice_vectors.to('angstrom').magnitude[0, 0] == pytest.approx(A)


@pytest.mark.parametrize('change, problem', [
    (dict(space_group_number=0), 'not in 1..230'),
    (dict(space_group_number=231), 'not in 1..230'),
    (dict(labels=['Si'] * 7 + ['Xx']), 'unknown elements'),
    (dict(wyckoff_sets=[dict(wyckoff_letter='a', element='Si',
                             indices=[0, 1, 2])]), 'exactly once'),
    (dict(wyckoff_sets=[dict(wyckoff_letter='a', element='Si',
                             indices=list(range(9)))]), 'outside'),
    (dict(wyckoff_sets=[dict(wyckoff_letter='a', element='Ge',
                             indices=list(range(8)))]), 'other elements'),
    (dict(wyckoff_sets=[]), 'no Wyckoff sets'),
    (dict(lattice_vectors=np.diag([A, A, 0]) * ureg.angstrom), 'degenerate cell'),
])
def test_problems_are_recorded_in_the_data_section(change, problem):
    archive, log = normalize(resolved(**change))
    problems = archive.data.resolved_structure.check_problems
    assert any(problem in p for p in problems)
    assert len(log.warnings) == 1 and problem in log.warnings[0]
    assert archive.results.material.elements == ['Si']


def test_composition_must_match_the_formula():
    archive, _ = normalize(resolved(), formula='SiO2')
    assert archive.data.resolved_structure.check_problems == [
        'cell composition Si does not match formula SiO2']


def test_entry_without_resolved_structure():
    archive, log = normalize(None)
    assert log.warnings == [] and results_content(archive) == ONLY_ELEMENTS


def test_entry_without_elements_gets_no_elements_in_results():
    archive, _ = normalize(resolved(), elements=None)
    assert set(results_content(archive)['material']) == {'topology'}


def test_multi_element_entry():
    rs = resolved(labels=['Si'] * 4 + ['C'] * 4,
                  wyckoff_sets=[dict(wyckoff_letter='a', element='Si',
                                     indices=[0, 1, 2, 3]),
                                dict(wyckoff_letter='c', element='C',
                                     indices=[4, 5, 6, 7])])
    archive, log = normalize(rs, formula='C4Si4', elements=('C', 'Si'))
    assert log.warnings == []
    node = assert_elements_and_one_node(archive, elements=('C', 'Si'))
    assert (node['chemical_formula_hill'], node['chemical_formula_iupac']) == (
        'C4Si4', 'SiC')
    assert node['atoms']['species'] == [14] * 4 + [6] * 4


def test_normalize_runs_with_a_standard_logger():
    entry = MaterialsEntry(formula='Si',
                           resolved_structure=resolved(space_group_number=0))
    archive = EntryArchive(data=entry)
    entry.normalize(archive, logging.getLogger('test'))
    assert archive.data.resolved_structure.check_problems


def test_built_entries_carry_the_checked_resolved_structure(tmp_path, monkeypatch):
    """build_entries -> archive JSON -> normalize: the resolved structure of
    the record (archive source for Q, MatID for R) arrives in the data
    section, passes the checks, and nothing is in results."""
    import json

    pytest.importorskip('matid')
    from nomad.datamodel import EntryArchive as Archive
    from nomad.datamodel import EntryMetadata
    from nomad_fakes import FakeCalc, FakeClient

    from nomad_materials.data_processing.materials_db import mbtr as M
    from nomad_materials.data_processing.materials_db import runner

    monkeypatch.undo()                 # the pipeline itself may run MatID (R)
    monkeypatch.setattr(M, 'dscribe_version', lambda: 'test')
    archives = {m: Archive(metadata=EntryMetadata(entry_id=f'E-{m}')) for m in 'QR'}
    runner.run_materials(
        runner.RunOptions(k=1, cache_dir=str(tmp_path / 'c')),
        {'material_ids': ['Q', 'R'], 'max_per_material': 5}, key='k',
        make_client=lambda cfg: FakeClient(), archives=archives,
        entry_ids={m: f'E-{m}' for m in 'QR'}, make_calc=FakeCalc)
    forbid_symmetry_analysis(monkeypatch)
    sources = {}
    for m, built in archives.items():
        data = json.loads(json.dumps(built.data.m_to_dict(with_root_def=True)))
        rs = data['resolved_structure']
        sources[m] = rs['structure_source']
        assert rs['space_group_number'] == 227 and 'check_problems' not in rs
        fresh = Archive(data=MaterialsEntry.m_from_dict(data))
        fresh.data.normalize(fresh, Logger())
        assert fresh.data.resolved_structure.check_problems is None
        assert_elements_and_one_node(fresh)
        assert (data['formula'], data['reduced_formula']) == ('Si8', 'Si')
    assert sources == {'Q': 'archive', 'R': 'matid'}


def test_node_positions_and_cell_in_metres():
    archive, _ = normalize(resolved())
    node = assert_elements_and_one_node(archive)
    np.testing.assert_allclose(node['atoms']['lattice_vectors'],
                               np.eye(3) * A * 1e-10, rtol=1e-12)
    np.testing.assert_allclose(node['atoms']['positions'],
                               np.asarray(DIAMOND) * A * 1e-10, rtol=1e-12,
                               atol=1e-22)
    cell = node['cell']
    assert [cell[k] for k in 'abc'] == pytest.approx([A * 1e-10] * 3)
    assert [cell[k] for k in ('alpha', 'beta', 'gamma')] == pytest.approx(
        [np.pi / 2] * 3)                                     # radians in NOMAD
    assert cell['volume'] == pytest.approx((A * 1e-10) ** 3)


def test_node_symmetry_equals_the_resolved_structure():
    archive, _ = normalize(resolved(point_group='m-3m',
                                    prototype_label_aflow='A_cF8_227_a'))
    node = assert_elements_and_one_node(archive)
    rs = archive.data.resolved_structure
    fields = ('space_group_number', 'space_group_symbol', 'crystal_system',
              'bravais_lattice', 'point_group', 'prototype_name',
              'prototype_label_aflow')
    assert node['symmetry'] == {f: getattr(rs, f) for f in fields}


def test_a_value_nomad_refuses_is_left_out_with_a_warning():
    archive, log = normalize(resolved(prototype_name='no such prototype'))
    node = assert_elements_and_one_node(archive)
    assert 'prototype_name' not in node['symmetry']
    assert any('prototype_name' in w for w in log.warnings)


def test_entries_built_before_get_no_node():
    """No positions in resolved_structure (built before): elements only."""
    archive, log = normalize(resolved(positions=None))
    assert results_content(archive) == ONLY_ELEMENTS and log.warnings == []


def test_normalize_computes_no_geometry(monkeypatch):
    """normalize copies: no cell or position arithmetic (the node equals
    the stored values even when they are inconsistent with the cell)."""
    rs = resolved()
    rs.a = 1.0 * ureg.angstrom              # deliberately not |lattice vector a|
    rs.positions = np.zeros((8, 3)) * ureg.angstrom
    archive, _ = normalize(rs)
    node = assert_elements_and_one_node(archive)
    assert node['cell']['a'] == pytest.approx(1e-10)
    assert node['atoms']['positions'] == [[0.0, 0.0, 0.0]] * 8
