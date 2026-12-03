import logging

from nomad.datamodel.datamodel import EntryArchive

from nomad_materials.schema_packages.materials_schema import MaterialsEntry

N_SILICON_ATOMS = 2


def test_normalize_builds_material_topology_without_atoms_property():
    entry = MaterialsEntry(
        formula='Si',
        material_id='material-1',
        representative_structure={
            'lattice_vectors': [
                [5.43, 0, 0],
                [0, 5.43, 0],
                [0, 0, 5.43],
            ],
            'atomic_positions': [
                {'element': 'Si', 'fractional': [0, 0, 0]},
                {'element': 'Si', 'fractional': [0.25, 0.25, 0.25]},
            ],
        },
    )
    archive = EntryArchive(data=entry)

    entry.normalize(archive, logging.getLogger('test'))

    system = archive.results.material.topology[0]
    assert system.n_atoms == N_SILICON_ATOMS
    assert system.elements == ['Si']
    assert system.chemical_formula_hill == 'Si2'
    assert system.material_id == 'material-1'
    assert system.cell is not None
