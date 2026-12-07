"""MaterialsEntry.normalize: checks the resolved structure in the data
section (problems into resolved_structure.check_problems, one warning) and
copies the elements into results.material.elements -- the only value it
writes into NOMAD's results section; never runs MatID or spglib. The cell is
stored in SI units."""

import logging

import numpy as np
import pytest
from nomad.datamodel.datamodel import EntryArchive
from nomad.units import ureg

from nomad_materials.schema_packages.materials_schema import (
    MaterialsEntry,
    ResolvedStructure,
    ResolvedWyckoffSet,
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
    rs = ResolvedStructure(**values)
    for ws in sets:
        rs.wyckoff_sets.append(ResolvedWyckoffSet(**ws))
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
    # results.material holds exactly the elements: no material_id,
    # composition, topology, symmetry, formulas or method
    assert results_content(archive) == ONLY_ELEMENTS
    # the resolved values stay as they were stored
    assert (rs.space_group_number, rs.prototype_name) == (227, 'diamond')
    assert rs.wyckoff_sets[0].x == 0.125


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
    assert results_content(archive) == ONLY_ELEMENTS


def test_composition_must_match_the_formula():
    archive, _ = normalize(resolved(), formula='SiO2')
    assert archive.data.resolved_structure.check_problems == [
        'cell composition Si does not match formula SiO2']


def test_entry_without_resolved_structure():
    archive, log = normalize(None)
    assert log.warnings == [] and results_content(archive) == ONLY_ELEMENTS


def test_entry_without_elements_writes_nothing_into_results():
    archive, _ = normalize(resolved(), elements=None)
    # NOMAD's EntryData.normalize adds an empty results section; nothing in it
    assert results_content(archive) == {}


def test_multi_element_entry():
    rs = resolved(labels=['Si'] * 4 + ['C'] * 4,
                  wyckoff_sets=[dict(wyckoff_letter='a', element='Si',
                                     indices=[0, 1, 2, 3]),
                                dict(wyckoff_letter='c', element='C',
                                     indices=[4, 5, 6, 7])])
    archive, log = normalize(rs, formula='C4Si4', elements=('C', 'Si'))
    assert log.warnings == []
    assert results_content(archive) == {'material': {'elements': ['C', 'Si']}}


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
        assert results_content(fresh) == ONLY_ELEMENTS
        assert (data['formula'], data['reduced_formula']) == ('Si8', 'Si')
    assert sources == {'Q': 'archive', 'R': 'matid'}
