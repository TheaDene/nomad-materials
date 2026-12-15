import pytest


@pytest.mark.skip(
    reason='plugin template leftover: tests the nomad_encyclopedia '
    'app, which this plugin does not have'
)
def test_importing_app():
    # this will raise an exception if pydantic model validation fails for th app
    from nomad_encyclopedia.apps import app_entry_point

    assert app_entry_point.app.label == 'NewApp'


def _quantities(obj):
    """Every quantity name the app configuration refers to."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in ('quantity', 'search_quantity', 'order_by') and isinstance(
                    value, str):
                yield value
            yield from _quantities(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _quantities(value)


RESULTS_ALLOWED = {'results.material.elements'}


def test_the_materials_app_reads_only_searchable_quantities():
    """Every column, menu item and widget reads a scalar data quantity
    (NOMAD 2.0.1 indexes no list-valued plugin quantity; the API refuses a
    whole request that asks for one), or results.material.elements, the one
    value a MaterialsEntry writes into results (ACTION_PLAN.md, Invariants)."""
    pytest.importorskip('nomad')
    from nomad_materials.apps import MATERIALS, entry_schema
    from nomad_materials.schema_packages.materials_schema import MaterialsEntry

    app = MATERIALS.app.model_dump(exclude_none=True)
    used = set(_quantities(app))
    assert used, 'no quantities found'
    assert {q for q in used if q.startswith('results.')} == RESULTS_ALLOWED
    assert f'data.reduced_formula#{entry_schema}' in used
    for q in used - RESULTS_ALLOWED:
        path, _, schema = q.partition('#')
        if schema:
            assert schema == entry_schema, q
            *sections, name = path.split('.')[1:]
            section = MaterialsEntry.m_def
            for sub in sections:              # grouped sub-sections
                sub_section = section.all_sub_sections[sub]
                assert not sub_section.repeats, q
                section = sub_section.sub_section
            assert section.all_quantities[name].shape == [], q
    widgets = app['dashboard']['widgets']
    table = next(w for w in widgets if w['type'] == 'periodic_table')
    assert table['search_quantity'] == 'results.material.elements'
    columns = {c.get('search_quantity') or c.get('quantity'): c
               for c in app['columns']}
    assert columns[f'data.reduced_formula#{entry_schema}']['label'] == 'Formula'
