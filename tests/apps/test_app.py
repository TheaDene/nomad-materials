import pytest


@pytest.mark.skip(
    reason='plugin template leftover: tests the nomad_encyclopedia '
    'app, which this plugin does not have'
)
def test_importing_app():
    # this will raise an exception if pydantic model validation fails for th app
    from nomad_encyclopedia.apps import app_entry_point

    assert app_entry_point.app.label == 'NewApp'
