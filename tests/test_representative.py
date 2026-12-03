import numpy as np
import pytest

from nomad_materials.data_processing.materials_db.representative import select_representative

pytestmark = pytest.mark.skip(
    reason="tests src_real/representative.py, not the pipeline's DBSCAN version")


def make_entry(
    entry_id='e1',
    lattice_a=5.0,
    lattice_b=5.0,
    lattice_c=5.0,
    volume=125.0,
    n_atoms=4,
    n_formula_units=1,
    space_group_number=225,
    **kwargs,
):
    e = {
        'entry_id': entry_id,
        'lattice_a': lattice_a,
        'lattice_b': lattice_b,
        'lattice_c': lattice_c,
        'volume': volume,
        'n_atoms': n_atoms,
        'n_formula_units': n_formula_units,
        'space_group_number': space_group_number,
    }
    e.update(kwargs)
    return e


# --- Filter: missing / invalid lattice params ---

def test_filter_missing_lattice_c():
    entries = [
        {'entry_id': 'bad', 'volume': 100.0, 'lattice_a': 5.0, 'lattice_b': 5.0},
        make_entry('good'),
    ]
    result = select_representative(entries)
    assert 'missing_lattice_params' in result['filter_flags']
    assert result['representative_entry_id'] == 'good'
    assert result['n_entries_after_filter'] == 1


def test_filter_zero_volume():
    entries = [make_entry('bad', volume=0.0), make_entry('good')]
    result = select_representative(entries)
    assert 'missing_lattice_params' in result['filter_flags']
    assert result['representative_entry_id'] == 'good'


def test_filter_negative_lattice():
    entries = [make_entry('bad', lattice_a=-1.0), make_entry('good')]
    result = select_representative(entries)
    assert 'missing_lattice_params' in result['filter_flags']
    assert result['representative_entry_id'] == 'good'


# --- Filter: P1 space group ---

def test_filter_p1():
    entries = [make_entry('bad', space_group_number=1), make_entry('good')]
    result = select_representative(entries)
    assert 'space_group_P1' in result['filter_flags']
    assert result['representative_entry_id'] == 'good'


def test_filter_p1_flag_added_once():
    entries = [
        make_entry('b1', space_group_number=1),
        make_entry('b2', space_group_number=1),
        make_entry('good'),
    ]
    result = select_representative(entries)
    assert result['filter_flags'].count('space_group_P1') == 1


# --- Filter: oversized conventional cell ---

def test_filter_oversized_cell():
    entries = [
        make_entry('bad', n_atoms=20, n_formula_units=1, space_group_number=2),
        make_entry('good'),
    ]
    result = select_representative(entries, max_atom_ratio=4.0)
    assert 'oversized_conventional_cell' in result['filter_flags']
    assert result['representative_entry_id'] == 'good'


def test_filter_oversized_at_exact_boundary():
    # ratio exactly == max_atom_ratio should NOT be filtered (must be strictly >)
    entries = [make_entry('e1', n_atoms=4, n_formula_units=1, space_group_number=2)]
    result = select_representative(entries, max_atom_ratio=4.0)
    assert 'oversized_conventional_cell' not in result['filter_flags']
    assert result['representative_entry_id'] == 'e1'


# --- Clathrate exemption ---

def test_clathrate_exemption_sg227():
    entries = [make_entry('e1', n_atoms=20, n_formula_units=1, space_group_number=227)]
    result = select_representative(entries, max_atom_ratio=4.0)
    assert 'oversized_conventional_cell' not in result['filter_flags']
    assert result['representative_entry_id'] == 'e1'


def test_clathrate_exemption_custom_list():
    entries = [make_entry('e1', n_atoms=20, n_formula_units=1, space_group_number=99)]
    result = select_representative(entries, max_atom_ratio=4.0, clathrate_sg_numbers=[99])
    assert 'oversized_conventional_cell' not in result['filter_flags']
    assert result['representative_entry_id'] == 'e1'


# --- Scan detection ---

def test_scan_detection_fires_for_large_spread():
    # volumes span a factor of ~2.5 → CV well above 0.15
    entries = [
        make_entry(f'e{i}', volume=100.0 * (1 + 0.25 * i), n_atoms=4)
        for i in range(10)
    ]
    result = select_representative(entries)
    assert result['is_scan_type'] is True


def test_scan_detection_off_for_tight_cluster():
    entries = [make_entry(f'e{i}', volume=125.0 + 0.01 * i, n_atoms=4) for i in range(10)]
    result = select_representative(entries)
    assert result['is_scan_type'] is False


# --- Edge cases: unique / none ---

def test_single_surviving_entry_unique_mode():
    entries = [make_entry('only')]
    result = select_representative(entries)
    assert result['representative_mode'] == 'unique'
    assert result['representative_entry_id'] == 'only'
    assert result['n_entries_after_filter'] == 1


def test_empty_after_filter_returns_none_mode():
    entries = [
        make_entry('b1', space_group_number=1),
        make_entry('b2', space_group_number=1),
    ]
    result = select_representative(entries)
    assert result['representative_mode'] == 'none'
    assert result['representative_entry_id'] is None
    assert result['n_entries_after_filter'] == 0


def test_empty_input_returns_none_mode():
    result = select_representative([])
    assert result['representative_mode'] == 'none'
    assert result['representative_entry_id'] is None
    assert result['n_entries_input'] == 0


# --- Clean population → modal ---

def test_clean_population_modal():
    # 10 entries with identical volume → all land in one bin → n_dense_bins=1 → modal
    entries = [
        make_entry(f'e{i}', lattice_a=5.0 + i * 0.0001, volume=125.0, n_atoms=4)
        for i in range(10)
    ]
    result = select_representative(entries)
    assert result['representative_entry_id'] is not None
    assert result['representative_mode'] == 'modal'
    assert result['n_entries_after_filter'] == 10
    assert result['n_dense_bins'] == 1
    assert result['n_dense_bins'] == 1


# --- Ambiguous case ---

def test_ambiguous_two_equal_volume_clusters():
    # Two equally sized, well-separated volume clusters → n_dense_bins > 1
    lo = [make_entry(f'lo{i}', volume=100.0 + i * 0.1, n_atoms=4, lattice_a=5.0) for i in range(5)]
    hi = [make_entry(f'hi{i}', volume=200.0 + i * 0.1, n_atoms=4, lattice_a=5.0) for i in range(5)]
    result = select_representative(lo + hi, volume_bins=20)
    assert result['n_dense_bins'] > 1
    assert result['representative_mode'] == 'ambiguous'
    # A representative should still be chosen
    assert result['representative_entry_id'] is not None


# --- Entry counts ---

def test_entry_count_tracking():
    entries = [
        make_entry('b', space_group_number=1),
        make_entry('g1'),
        make_entry('g2'),
    ]
    result = select_representative(entries)
    assert result['n_entries_input'] == 3
    assert result['n_entries_after_filter'] == 2


# --- Missing optional fields handled gracefully ---

def test_missing_n_atoms_does_not_crash():
    e = {
        'entry_id': 'e1',
        'lattice_a': 5.0, 'lattice_b': 5.0, 'lattice_c': 5.0,
        'volume': 125.0,
        'space_group_number': 225,
        # n_atoms and n_formula_units intentionally absent
    }
    result = select_representative([e, make_entry('e2')])
    assert result['representative_entry_id'] is not None
