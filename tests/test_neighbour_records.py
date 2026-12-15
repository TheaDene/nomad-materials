"""A rebuilt neighbour list that is the same as before keeps its earlier row
and "changed" stamp, so its entry stays identical and is not sent to NOMAD
again. Anything that does change the list gives it the new build's stamp."""

import numpy as np
import pytest

from nomad_materials.data_processing.materials_db.knn import EMPTY, Neighbours
from nomad_materials.data_processing.materials_db.neighbours import (
    SAME_VALUE_RTOL,
    neighbour_records,
    same_list,
)

HASH = 'h1'


def lists(d2=0.5, k=2, short=False):
    """Neighbours of 'a' (b, c) and of 'b' (a; c unless ``short``)."""
    nbr = np.array([['b', 'c'], ['a', EMPTY if short else 'c']])[:, :k]
    d2s = np.array([[d2, 0.9], [d2, np.inf if short else 0.7]])[:, :k]
    cos = np.array([[0.8, 0.6], [0.8, np.nan if short else 0.65]])[:, :k]
    return Neighbours(ids=np.array(['a', 'b']), nbr=nbr, d2=d2s, cos=cos)


def records(nb, built, previous=None, descriptor_hash=HASH):
    return {r['material_id']: r
            for r in neighbour_records(nb, descriptor_hash, built, previous)}


def test_first_build_stamps_every_list_and_drops_padding():
    rows = records(lists(short=True), 'b1')
    assert rows['a']['neighbours'] == [['b', 0.5, 0.8], ['c', 0.9, 0.6]]
    assert rows['b']['neighbours'] == [['a', 0.5, 0.8]]
    assert {r['changed'] for r in rows.values()} == {'b1'}
    assert {r['built'] for r in rows.values()} == {'b1'}


def test_an_unchanged_list_keeps_its_row_and_stamp():
    old = records(lists(), 'b1')
    # recomputed: the same values up to summation order
    new = records(lists(d2=0.5 * (1 + SAME_VALUE_RTOL / 2)), 'b2', old)
    for m in ('a', 'b'):
        assert new[m]['built'] == 'b2'
        assert new[m]['changed'] == 'b1'
        assert new[m]['neighbours'] is old[m]['neighbours']


def test_a_list_kept_twice_keeps_its_first_stamp():
    first = records(lists(), 'b1')
    second = records(lists(), 'b2', first)
    assert records(lists(), 'b3', second)['a']['changed'] == 'b1'


@pytest.mark.parametrize(
    ('change', 'previous_hash'),
    [
        ({'d2': 0.5 * (1 + 1e-6)}, HASH),   # a distance beyond the tolerance
        ({'short': True}, HASH),            # a neighbour fewer
        ({'k': 1}, HASH),                   # another k
        ({}, 'h0'),                         # another descriptor
    ],
)
def test_a_changed_list_gets_the_new_stamp(change, previous_hash):
    old = records(lists(), 'b1', descriptor_hash=previous_hash)
    new = records(lists(**change), 'b2', old)
    assert new['b']['changed'] == 'b2'


def test_same_list():
    row = [['b', 0.5, 0.8], ['c', 0.9, 0.6]]
    assert same_list(row, [list(r) for r in row])
    assert not same_list(row, row[::-1])                    # order counts
    assert not same_list(row, row[:1])
    assert not same_list(row, [['x', 0.5, 0.8], row[1]])     # another neighbour
    assert not same_list(row, [['b', 0.5, 0.81], row[1]])    # another similarity
    # tolerance relative to the value, at least absolute for small values
    assert same_list([['b', 1e-12, 0.0]], [['b', 0.0, 1e-12]])
    assert same_list([['b', 1e6 * (1 + 1e-10), 0.0]], [['b', 1e6, 0.0]])
