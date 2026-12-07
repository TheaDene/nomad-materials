# nomad-materials/src/nomad_materials/apps/__init__.py
from nomad.config.models.plugins import AppEntryPoint
from nomad.config.models.ui import (
    App,
    Column,
    Menu,
    MenuItemHistogram,
    MenuItemOption,
    MenuItemPeriodicTable,
    MenuItemTerms,
    Pagination,
    RowActions,
    RowActionURL,
    Rows,
    SearchQuantities,
)

from nomad_materials.data_processing.materials_db.graph_stats import (
    SIMILARITY_BINS,
    UNIQUENESS_LABELS,
)
from nomad_materials.data_processing.materials_db.layout import KNN_K

entry_schema = 'nomad_materials.schema_packages.materials_schema.MaterialsEntry'

# NOTE: only quantities that the parser actually
# populates are exposed as columns / menu items here. Planned quantities that
# exist in the schema but are not filled yet (band gaps, metal_fraction,
# author/upload/code coverage, is_scan_type, n_entries_after_filter,
# n_dense_bins, ...) are deliberately left out until a data source exists,
# so the GUI never shows permanently empty facets.
#
# The kNN neighbour table (data.nearest_neighbors) is NOT exposed here: it is a
# repeating sub-section, so its fields are non-scalar and cannot be faceted --
# the same constraint that applies to wyckoff_positions.wyckoff_letter. The
# facetable projection of it is the flat knn_* summary quantities below.

NEIGHBOURHOOD_TITLE = f'Neighbourhood similarity (mean of {KNN_K} nearest)'
NEIGHBOURHOOD_DESCRIPTION = (
    f'Mean similarity to the {KNN_K} most similar materials in this set, compared '
    'element pair by element pair (distances and angles). High: the material '
    'sits in a dense neighbourhood of close relatives (polymorphs, '
    'substitutions); low: it has no close analogue here. Materials with '
    'different elements score low even with the same crystal structure.'
)


# Columns of the NOMAD dashboard grid per breakpoint (nomad-gui
# WidgetGrid.tsx). The periodic table always takes 12 columns; on wide
# screens the terms widgets take TERMS_W columns and the two stacked
# histograms the rest of the row.
GRID_COLS = {'sm': 12, 'md': 18, 'lg': 24, 'xl': 30, 'xxl': 36}
TERMS_W = {'lg': 4, 'xl': 6, 'xxl': 8}
WIDGETS = ('elements', 'crystal_system', 'prototype', 'entries', 'neighbourhood')


def _positions(bp: str) -> dict:
    """(x, y, w, h) of every widget at breakpoint ``bp``."""
    cols = GRID_COLS[bp]
    if bp in TERMS_W:                    # periodic table | terms | histograms
        t = TERMS_W[bp]
        h = cols - 12 - t
        return {'elements': (0, 0, 12, 8),
                'crystal_system': (12, 0, t, 4), 'prototype': (12, 4, t, 4),
                'entries': (12 + t, 0, h, 4), 'neighbourhood': (12 + t, 4, h, 4)}
    if bp == 'md':                       # terms beside the table, histograms below
        return {'elements': (0, 0, 12, 8),
                'crystal_system': (12, 0, 6, 4), 'prototype': (12, 4, 6, 4),
                'entries': (0, 8, 9, 5), 'neighbourhood': (9, 8, 9, 5)}
    heights = {'elements': 8, 'crystal_system': 4, 'prototype': 4,  # sm: stacked
               'entries': 5, 'neighbourhood': 5}
    out, y = {}, 0
    for name in WIDGETS:
        out[name] = (0, y, cols, heights[name])
        y += heights[name]
    return out


def layout(name: str) -> dict:
    """Grid layout of one dashboard widget for every breakpoint."""
    out = {}
    for bp in GRID_COLS:
        x, y, w, h = _positions(bp)[name]
        out[bp] = {'x': x, 'y': y, 'w': w, 'h': h, 'minW': min(w, 4), 'minH': 4}
    return out


MATERIALS = AppEntryPoint(
    name='Materials',
    description='Materials (NOMAD app)',
    app=App(
        label='Materials',
        path='materials',
        category='Theory',
        description=f'Browse crystalline materials. Neighbours are the k = {KNN_K} '
        'most similar materials by cosine similarity of element-resolved MBTR '
        'descriptors of the representative structures.',
        search_quantities=SearchQuantities(
            include=[f'*#{entry_schema}'],
        ),
        filters_locked={'section_defs.definition_qualified_name': [f'{entry_schema}']},
        columns=[
            # reduced formula (SiC, Si) from the data section, the convention
            # of the closest-material label (entries.closest_material_label)
            Column(
                quantity=f'data.reduced_formula#{entry_schema}',
                label='Formula',
                selected=True,
            ),
            Column(
                quantity=f'data.formula#{entry_schema}',
                label='Cell formula',
                selected=False,
            ),
            Column(
                quantity=f'data.space_group#{entry_schema}',
                label='Space group',
                selected=True,
            ),
            Column(
                quantity=f'data.prototype_label#{entry_schema}',
                label='Prototype',
                selected=True,
            ),
            Column(
                quantity=f'data.space_group_number#{entry_schema}',
                label='Space group number',
                selected=False,
            ),
            Column(
                quantity=f'data.n_entries#{entry_schema}',
                label='Entries',
                selected=True,
            ),
            Column(
                quantity=f'data.representative_mode#{entry_schema}',
                label='Representative mode',
                selected=False,
            ),
            Column(
                quantity=f'data.n_entries_clustered#{entry_schema}',
                label='Entries clustered',
                selected=False,
            ),
            Column(
                quantity=f'data.rep_mean_similarity#{entry_schema}',
                label='Representative similarity',
                selected=False,
            ),
            Column(
                quantity=f'data.knn_nearest_similarity#{entry_schema}',
                label='Similarity to closest material',
                selected=False,
            ),
            Column(
                quantity=f'data.knn_same_elements#{entry_schema}',
                label='Neighbours with same elements',
                selected=False,
            ),
            Column(
                quantity=f'data.material_id#{entry_schema}',
                label='Material ID',
                selected=True,
            ),
        ],
        pagination=Pagination(order_by=f'data.n_entries#{entry_schema}', order='desc'),
        # no link inside a table cell is possible: the closest material opens
        # from a row action (path without the schema suffix, as the search
        # hits carry data quantities)
        rows=Rows(
            actions=RowActions(
                items=[
                    RowActionURL(
                        path='data.knn_nearest_url',
                        description='Open closest material',
                    )
                ]
            )
        ),
        menu=Menu(
            title='Materials',
            items=[
                Menu(
                    title='Elements / Formula',
                    # wide enough for a readable periodic table (as NOMAD's
                    # own apps use for their element menu)
                    size='xl',
                    items=[
                        # results.material.elements: the one value a
                        # MaterialsEntry writes into results (NOMAD 2.0.1
                        # indexes no list-valued plugin quantity such as
                        # data.elements; ACTION_PLAN.md, Invariants)
                        MenuItemPeriodicTable(quantity='results.material.elements'),
                        MenuItemTerms(
                            quantity=f'data.reduced_formula#{entry_schema}'),
                    ],
                ),
                Menu(
                    title='Structure',
                    items=[
                        MenuItemTerms(quantity=f'data.space_group#{entry_schema}'),
                        MenuItemTerms(
                            title='Parent space group (0.4 Å)',
                            quantity=f'data.parent_space_group#{entry_schema}',
                        ),
                        MenuItemTerms(quantity=f'data.crystal_system#{entry_schema}'),
                        MenuItemTerms(quantity=f'data.bravais_lattice#{entry_schema}'),
                        MenuItemTerms(quantity=f'data.pearson_symbol#{entry_schema}'),
                    ],
                ),
                Menu(
                    title='Material Similarity',
                    # wider than the default (21rem): histograms and labels
                    # are not cut off
                    size='lg',
                    items=[
                        MenuItemHistogram(
                            title=NEIGHBOURHOOD_TITLE,
                            x=f'data.knn_mean_similarity#{entry_schema}',
                            n_bins=SIMILARITY_BINS,
                        ),
                        # graph statistics: only set after a full run over
                        # all materials (graph_stats.py)
                        # stored values unique / typical / representative
                        # (graph_stats.py), shown with what they mean
                        MenuItemTerms(
                            title=f'How often other materials list it among their '
                                  f'{KNN_K} nearest',
                            quantity=f'data.knn_uniqueness#{entry_schema}',
                            show_input=False,
                            options={value: MenuItemOption(label=label)
                                     for value, label in UNIQUENESS_LABELS.items()},
                        ),
                        MenuItemHistogram(
                            title=f'Number of materials listing it among their '
                                  f'{KNN_K} nearest',
                            x=f'data.knn_in_degree#{entry_schema}',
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
                    'search_quantity': 'results.material.elements',
                    'layout': layout('elements'),
                },
                {
                    'type': 'terms',
                    'title': 'Crystal system',
                    'search_quantity': f'data.crystal_system#{entry_schema}',
                    'show_input': False,
                    'layout': layout('crystal_system'),
                },
                {
                    'type': 'terms',
                    'title': 'Prototype',
                    'search_quantity': f'data.prototype_label#{entry_schema}',
                    'show_input': False,
                    'layout': layout('prototype'),
                },
                # right-hand column: the two histograms stacked, together as
                # high as the periodic table
                {
                    'type': 'histogram',
                    'title': 'Entries per material',
                    'x': {
                        'search_quantity': f'data.n_entries#{entry_schema}',
                        'title': 'Entries per material',
                        'scale': 'log',
                    },
                    'layout': layout('entries'),
                },
                {
                    'type': 'histogram',
                    'title': NEIGHBOURHOOD_TITLE,
                    'description': NEIGHBOURHOOD_DESCRIPTION,
                    'x': {
                        'search_quantity': (
                            f'data.knn_mean_similarity#{entry_schema}'
                        ),
                        'title': 'Mean similarity',
                    },
                    # as the stored histogram of the entries' "Position in
                    # the database" figure (graph_stats.SIMILARITY_BINS)
                    'nbins': SIMILARITY_BINS,
                    'layout': layout('neighbourhood'),
                },
            ]
        },
    ),
)
