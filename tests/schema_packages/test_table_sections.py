"""The list tables of the data section (nearest neighbours, Wyckoff sets):
rows -> aligned lists (table_columns, what the action writes) -> section ->
rows (table_rows, what the GUI and analyses read) gives the rows back, with
missing values left out instead of shown as fills (NaN, '')."""

import math

import pytest

pytest.importorskip('nomad')

from nomad_materials.data_processing.materials_db.entries import (  # noqa: E402
    ROW_FILL,
)
from nomad_materials.schema_packages.materials_schema import (  # noqa: E402
    NearestNeighbors,
    ResolvedWyckoffSets,
    table_columns,
)

WYCKOFF = ('wyckoff_letter', 'element', 'indices', 'x', 'y', 'z')
NEIGHBOURS = ('rank', 'descriptor', 'entry_id', 'material_id', 'similarity',
              'same_element_set')


def test_wyckoff_sets_round_trip_with_ragged_indices_and_missing_values():
    sets = [
        {'wyckoff_letter': 'a', 'element': 'Ga', 'indices': [0, 1, 2, 3]},
        {'wyckoff_letter': 'e', 'element': 'N', 'indices': [4, 5], 'x': 0.25},
        {'wyckoff_letter': 'h', 'element': 'N', 'indices': [6],
         'x': 0.1, 'z': 0.3},
    ]
    columns = table_columns(sets, WYCKOFF, ROW_FILL)
    assert columns['indices'] == [0, 1, 2, 3, 4, 5, 6]
    assert columns['n_indices'] == [4, 2, 1]
    assert 'y' not in columns                     # no row has it: no column
    assert columns['wyckoff_letter'] == ['a', 'e', 'h']
    assert math.isnan(columns['x'][0])            # filled, not dropped
    rows = ResolvedWyckoffSets(**columns).rows()
    assert rows == sets


def test_a_set_without_atoms_keeps_its_place():
    sets = [{'wyckoff_letter': 'a', 'element': 'Si', 'indices': [0, 1]},
            {'wyckoff_letter': 'b', 'element': 'Si'},
            {'wyckoff_letter': 'c', 'element': 'Si', 'indices': [2]}]
    columns = table_columns(sets, WYCKOFF, ROW_FILL)
    assert columns['n_indices'] == [2, 0, 1]
    rows = ResolvedWyckoffSets(**columns).rows()
    assert [r['indices'] for r in rows] == [[0, 1], [], [2]]


def test_nearest_neighbours_round_trip():
    table = [
        {'rank': 1, 'descriptor': 'elem', 'entry_id': 'e1', 'material_id': 'm1',
         'similarity': 0.9, 'same_element_set': True},
        {'rank': 2, 'descriptor': 'elem', 'entry_id': 'e2',
         'similarity': 0.7, 'same_element_set': False},   # material id unknown
    ]
    section = NearestNeighbors(**table_columns(table, NEIGHBOURS, ROW_FILL))
    assert list(section.material_id) == ['m1', '']
    rows = section.rows()
    assert rows == table
    assert all(type(r['rank']) is int for r in rows)


def test_empty_tables():
    assert table_columns([], WYCKOFF, ROW_FILL) == {}
    assert ResolvedWyckoffSets().rows() == []
    assert NearestNeighbors().rows() == []
