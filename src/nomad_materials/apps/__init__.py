# nomad-materials/src/nomad_materials/apps/__init__.py
from nomad.config.models.plugins import AppEntryPoint
from nomad.config.models.ui import (
    App,
    Column,
    Menu,
    MenuItemHistogram,
    MenuItemPeriodicTable,
    MenuItemTerms,
    SearchQuantities,
)

entry_schema = 'nomad_materials.schema_packages.materials_schema.MaterialsEntry'
section_schema = 'nomad_materials.schema_packages.materials_schema.Materials'

# NOTE: only quantities that the parser (or the offline augment step) actually
# populates are exposed as columns / menu items here. Planned quantities that
# exist in the schema but are not filled yet (band gaps, metal_fraction,
# author/upload/code coverage, is_scan_type, n_entries_after_filter,
# n_dense_bins, ...) are deliberately left out until a data source exists,
# so the GUI never shows permanently empty facets.

MATERIALS = AppEntryPoint(
    name='Materials',
    description='Materials (NOMAD app)',
    app=App(
        label='Materials',
        path='materials',
        category='Theory',
        description='Browse crystalline materials.',
        search_quantities=SearchQuantities(
            include=[f'*#{entry_schema}'],
        ),
        filters_locked={'section_defs.definition_qualified_name': [f'{entry_schema}']},
        columns=[
            Column(
                quantity=f'data.materials.formula#{entry_schema}',
                label='formula',
                selected=True,
            ),
            Column(
                quantity=f'data.materials.name#{entry_schema}',
                label='name',
                selected=True,
            ),
            Column(
                quantity=f'data.materials.prototype_label#{entry_schema}',
                label='prototype',
                selected=True,
            ),
            Column(
                quantity=f'data.materials.space_group_most_common#{entry_schema}',
                label='space group',
                selected=True,
            ),
            Column(
                quantity=f'data.materials.space_group_number_most_common#{entry_schema}',
                label='sg #',
                selected=False,
            ),
            Column(
                quantity=f'data.materials.n_elements#{entry_schema}',
                label='n elements',
                selected=True,
            ),
            Column(
                quantity=f'data.materials.n_entries#{entry_schema}',
                label='entries',
                selected=True,
            ),
            # populated for raw dbs only (consensus is skipped on
            # pre-augmented dbs), hence not selected by default
            Column(
                quantity=f'data.materials.dominant_prototype_fraction#{entry_schema}',
                label='dominant frac',
                selected=False,
            ),
            Column(
                quantity=f'data.materials.representative_mode#{entry_schema}',
                label='repr. mode',
                selected=False,
            ),
            Column(
                quantity=f'data.materials.n_entries_clustered#{entry_schema}',
                label='entries clustered',
                selected=False,
            ),
            Column(
                quantity=f'data.materials.rep_mean_similarity#{entry_schema}',
                label='repr. similarity',
                selected=False,
            ),
        ],
        menu=Menu(
            title='Materials',
            items=[
                Menu(
                    title='Formula',
                    items=[
                        MenuItemTerms(quantity=f'data.materials.formula#{entry_schema}')
                    ],
                ),
                Menu(
                    title='Structure',
                    items=[
                        MenuItemTerms(
                            quantity=f'data.materials.prototype_label#{entry_schema}'
                        ),
                        MenuItemTerms(
                            quantity=f'data.materials.space_group_most_common#{entry_schema}'
                        ),
                        MenuItemTerms(
                            quantity=f'data.materials.crystal_system_most_common#{entry_schema}'
                        ),
                        MenuItemTerms(
                            quantity=f'data.materials.bravais_lattice_most_common#{entry_schema}'
                        ),
                        MenuItemTerms(
                            quantity=f'data.materials.pearson_symbol#{entry_schema}'
                        ),
                    ],
                ),
                Menu(
                    title='Elements',
                    items=[MenuItemPeriodicTable(quantity='results.material.elements')],
                ),
                Menu(
                    title='Coverage',
                    items=[
                        MenuItemHistogram(
                            quantity=f'data.materials.n_entries#{entry_schema}'
                        ),
                    ],
                ),
                Menu(
                    title='Representative',
                    items=[
                        MenuItemTerms(
                            quantity=f'data.materials.representative_mode#{entry_schema}'
                        ),
                        MenuItemHistogram(
                            quantity=f'data.materials.n_entries_clustered#{entry_schema}'
                        ),
                        MenuItemHistogram(
                            quantity=f'data.materials.rep_mean_similarity#{entry_schema}'
                        ),
                    ],
                ),
            ],
        ),
        dashboard={
            'widgets': [
                {
                    'type': 'periodic_table',
                    'title': 'Elements',
                    'quantity': 'results.material.elements',
                    'layout': {
                        'lg': {'h': 8, 'minH': 6, 'minW': 6, 'w': 12, 'x': 0, 'y': 0},
                        'md': {'h': 8, 'minH': 6, 'minW': 6, 'w': 12, 'x': 0, 'y': 0},
                        'sm': {'h': 8, 'minH': 6, 'minW': 6, 'w': 12, 'x': 0, 'y': 0},
                        'xl': {'h': 8, 'minH': 6, 'minW': 6, 'w': 12, 'x': 0, 'y': 0},
                        'xxl': {'h': 8, 'minH': 6, 'minW': 6, 'w': 12, 'x': 0, 'y': 0},
                    },
                },
                {
                    'type': 'terms',
                    'title': 'Most common space groups',
                    'quantity': f'data.materials.space_group_most_common#{entry_schema}',
                    # optional: show top N buckets
                    # "size": 20,
                    # optional: sort by count desc (default in most setups)
                    # "order": {"_count": "desc"},
                    'layout': {
                        'lg': {'h': 8, 'minH': 6, 'minW': 6, 'w': 12, 'x': 12, 'y': 0},
                        'md': {'h': 8, 'minH': 6, 'minW': 6, 'w': 12, 'x': 0, 'y': 8},
                        'sm': {'h': 8, 'minH': 6, 'minW': 6, 'w': 12, 'x': 0, 'y': 8},
                        'xl': {'h': 8, 'minH': 6, 'minW': 6, 'w': 12, 'x': 12, 'y': 0},
                        'xxl': {'h': 8, 'minH': 6, 'minW': 6, 'w': 12, 'x': 13, 'y': 0},
                    },
                },
                {
                    'type': 'terms',
                    'title': 'Most common prototypes',
                    'quantity': f'data.materials.prototype_label#{entry_schema}',
                    # "size": 20,
                    # "order": {"_count": "desc"},
                    'layout': {
                        'lg': {'h': 8, 'minH': 6, 'minW': 6, 'w': 12, 'x': 0, 'y': 8},
                        'md': {'h': 8, 'minH': 6, 'minW': 6, 'w': 12, 'x': 0, 'y': 16},
                        'sm': {'h': 8, 'minH': 6, 'minW': 6, 'w': 12, 'x': 0, 'y': 16},
                        'xl': {'h': 8, 'minH': 6, 'minW': 6, 'w': 12, 'x': 0, 'y': 8},
                        'xxl': {'h': 8, 'minH': 6, 'minW': 6, 'w': 13, 'x': 0, 'y': 8},
                    },
                },
            ]
        },
    ),
)
