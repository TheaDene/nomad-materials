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
                quantity=f'data.formula#{entry_schema}',
                label='formula',
                selected=True,
            ),
            Column(
                quantity=f'data.name#{entry_schema}',
                label='name',
                selected=True,
            ),
            Column(
                quantity=f'data.prototype_label#{entry_schema}',
                label='prototype',
                selected=True,
            ),
            Column(
                quantity=f'data.space_group#{entry_schema}',
                label='space group',
                selected=True,
            ),
            Column(
                quantity=f'data.space_group_number#{entry_schema}',
                label='sg #',
                selected=False,
            ),
            Column(
                quantity=f'data.n_elements#{entry_schema}',
                label='n elements',
                selected=True,
            ),
            Column(
                quantity=f'data.n_entries#{entry_schema}',
                label='entries',
                selected=True,
            ),
            Column(
                quantity=f'data.representative_mode#{entry_schema}',
                label='repr. mode',
                selected=False,
            ),
            Column(
                quantity=f'data.n_entries_clustered#{entry_schema}',
                label='entries clustered',
                selected=False,
            ),
            Column(
                quantity=f'data.rep_mean_similarity#{entry_schema}',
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
                        MenuItemTerms(quantity=f'data.formula#{entry_schema}')
                    ],
                ),
                Menu(
                    title='Structure',
                    items=[
                        MenuItemTerms(
                            quantity=f'data.prototype_label#{entry_schema}'
                        ),
                        MenuItemTerms(
                            quantity=f'data.space_group#{entry_schema}'
                        ),
                        MenuItemTerms(
                            quantity=f'data.crystal_system#{entry_schema}'
                        ),
                        MenuItemTerms(
                            quantity=f'data.bravais_lattice#{entry_schema}'
                        ),
                        MenuItemTerms(
                            quantity=f'data.pearson_symbol#{entry_schema}'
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
                            quantity=f'data.n_entries#{entry_schema}'
                        ),
                    ],
                ),
                Menu(
                    title='Representative',
                    items=[
                        MenuItemTerms(
                            quantity=f'data.representative_mode#{entry_schema}'
                        ),
                        MenuItemHistogram(
                            quantity=f'data.n_entries_clustered#{entry_schema}'
                        ),
                        MenuItemHistogram(
                            quantity=f'data.rep_mean_similarity#{entry_schema}'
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
                    'title': 'space groups',
                    'quantity': f'data.space_group#{entry_schema}',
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
                    'title': 'Prototypes',
                    'quantity': f'data.prototype_label#{entry_schema}',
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
