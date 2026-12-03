"""The 'closest material' label of the overview table (entries.py)."""

from nomad_materials.data_processing.materials_db.entries import (
    closest_material_label,
)


def test_label_has_formula_space_group_and_similarity():
    record = {'formula': 'CSi', 'symmetry': {'space_group_symbol': 'F-43m'}}
    assert closest_material_label(record, 0.9712) == 'SiC (F-43m) · 0.971'


def test_label_without_space_group():
    assert closest_material_label({'formula': 'Si8'}, 0.5) == 'Si · 0.500'


def test_no_label_without_record_or_similarity():
    assert closest_material_label(None, 0.9) is None
    assert closest_material_label({'formula': 'Si'}, None) is None
