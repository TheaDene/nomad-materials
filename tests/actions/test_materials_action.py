"""The materials action entry point and models:
it loads, its workflow imports in Temporal's sandbox, NOMAD builds the
expected start form, the input becomes a valid materials config, and its
options are the pipeline's options."""
import asyncio
import re
from importlib.metadata import EntryPoint

import pytest

pytest.importorskip("temporalio")
pytest.importorskip("nomad")
from nomad_fakes import PAT  # noqa: E402
from pydantic import ValidationError  # noqa: E402

ENTRY_POINT = "nomad_materials.actions.materials:materials_action"

# snake_case verb_noun, input model <CamelCase>Input
PLANNED_ACTIVITIES = [
    "prepare_run", "fetch_chunk", "compute_chunk", "compute_neighbors",
    "compute_graph_stats", "build_entries_chunk", "start_processing",
    "get_processing_status", "finalize_run",
]


@pytest.fixture(scope="module")
def entry_point():
    # loaded the way NOMAD loads plugin entry points (pyproject.toml value)
    return EntryPoint(name="materials_action", value=ENTRY_POINT,
                      group="nomad.plugin").load()


def test_pyproject_registers_the_entry_point():
    from pathlib import Path

    import tomllib

    pyproject = tomllib.loads(
        (Path(__file__).parents[2] / "pyproject.toml").read_text())
    assert pyproject["project"]["entry-points"]["nomad.plugin"][
        "materials_action"] == ENTRY_POINT


def test_entry_point_loads_an_action_on_the_cpu_queue(entry_point):
    from nomad.actions import TaskQueue
    from nomad.actions.action import Action

    from nomad_materials.actions.materials import MaterialsActionEntryPoint
    from nomad_materials.actions.materials.workflows import MaterialsWorkflow

    assert isinstance(entry_point, MaterialsActionEntryPoint)
    assert entry_point.name == "MaterialsAction"
    action = entry_point.load()
    assert isinstance(action, Action)
    assert action.task_queue == TaskQueue.CPU == entry_point.task_queue
    assert action.workflow is MaterialsWorkflow
    from nomad_materials.actions.materials.activities import ACTIVITIES
    assert action.activities == ACTIVITIES and len(ACTIVITIES) == 9


def test_workflow_runs_in_the_temporal_sandbox():
    """The sandbox re-imports actions/materials/__init__.py (the workflow's
    parent package): it must not import nomad.config itself."""
    from temporalio import workflow
    from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner

    from nomad_materials.actions.materials.workflows import (
        WORKFLOW_NAME,
        MaterialsWorkflow,
    )

    defn = workflow._Definition.must_from_class(MaterialsWorkflow)
    assert defn.name == WORKFLOW_NAME == ENTRY_POINT

    async def prepare():               # raises if an import is restricted
        SandboxedWorkflowRunner().prepare_workflow(defn)
    asyncio.run(prepare())


def test_start_form(entry_point):
    from nomad.actions.plugin_adapter import _get_param_schema

    from nomad_materials.actions.materials.workflows import MaterialsWorkflow

    schema = _get_param_schema(MaterialsWorkflow.run, entry_point=entry_point)
    # user_id is filled in by NOMAD, position is internal
    assert set(schema["properties"]) == {
        "material_ids", "material_ids_text", "max_per_material", "query",
        "min_samples", "force_recompute", "ego_graph_two_hops", "resume_run_id",
        "pat"}
    assert schema["required"] == ["pat"]           # ids or resume: validator
    assert schema["properties"]["pat"]["format"] == "password"     # not shown


def test_nomad_validates_the_start_input(entry_point, monkeypatch):
    """validate_action_arg (NOMAD's API) accepts a form submission."""
    from nomad.actions import plugin_adapter

    monkeypatch.setattr(plugin_adapter, "get_actions",
                        lambda: {ENTRY_POINT: entry_point})
    data = plugin_adapter.validate_action_arg(
        ENTRY_POINT, {"user_id": "u", "pat": PAT, "material_ids": ["m1"]})
    assert data.material_ids == ["m1"]


@pytest.mark.parametrize("ids", [[], [""], ["  "]])
def test_input_rejects_empty_material_ids(ids):
    from nomad_materials.actions.materials.models import MaterialsWorkflowInput

    with pytest.raises(ValidationError):
        MaterialsWorkflowInput(user_id="u", pat=PAT, material_ids=ids)


@pytest.mark.parametrize("bad", [
    "/abs/path", "..", ".", "../../x", "a/b", "a\\b", "m1\nm2", "m 1", "m*",
    "x" * 129])
def test_listed_material_ids_cannot_be_paths(bad):
    """An id names a folder of the run and of the upload (written, and
    deleted before a retry writes it again): the list takes the same
    characters as the pasted text."""
    from nomad_materials.actions.materials.models import MaterialsWorkflowInput

    with pytest.raises(ValidationError):
        MaterialsWorkflowInput(user_id="u", pat=PAT, material_ids=["m1", bad])


def test_resume_needs_no_material_ids():
    from nomad_materials.actions.materials.models import MaterialsWorkflowInput

    data = MaterialsWorkflowInput(user_id="u", pat=PAT, resume_run_id="run-1")
    assert data.material_ids == []


@pytest.mark.parametrize("run_id", ["../x", "a/b", ".", "", "x" * 65])
def test_run_ids_cannot_leave_the_runs_directory(run_id):
    from nomad_materials.actions.materials.models import (
        FetchChunkInput,
        MaterialsWorkflowInput,
    )

    with pytest.raises(ValidationError):
        MaterialsWorkflowInput(user_id="u", pat=PAT, resume_run_id=run_id)
    with pytest.raises(ValidationError):
        FetchChunkInput(run_id=run_id, chunk_index=0)


def test_input_is_a_materials_config():
    """to_config() is exactly the settings a run config may set
    (runner.CONFIG_SETTINGS), with the pipeline's defaults."""
    from nomad_materials.actions.materials.models import MaterialsWorkflowInput
    from nomad_materials.data_processing.materials_db.layout import (
        MaterialsSettings,
    )
    from nomad_materials.data_processing.materials_db.runner import (
        CONFIG_SETTINGS,
        RunOptions,
        check_config,
    )

    data = MaterialsWorkflowInput(user_id="u", pat=PAT, material_ids=[" m1 ", "m2"])
    cfg = data.to_config()
    assert check_config(cfg) is cfg
    assert cfg["material_ids"] == ["m1", "m2"]
    assert set(cfg) == {"material_ids", *CONFIG_SETTINGS}
    assert RunOptions().settings(cfg) == MaterialsSettings()


def test_activity_input_models_follow_the_naming():
    from nomad_materials.actions.materials import models

    for name in PLANNED_ACTIVITIES:
        assert re.fullmatch(r"[a-z]+(_[a-z]+)+", name), name
        model = "".join(part.capitalize() for part in name.split("_")) + "Input"
        assert issubclass(getattr(models, model), models.RunInput), model


def test_continue_as_new_input_carries_no_ids():
    """The workflow continues as new with the run id only; where to continue
    comes from prepare_run (read from disk), not from the input."""
    from nomad_materials.actions.materials.models import (
        MaterialsWorkflowInput,
        PrepareRunOutput,
    )

    data = MaterialsWorkflowInput(user_id="u", pat=PAT, resume_run_id="r1")
    assert data.material_ids == []
    again = MaterialsWorkflowInput.model_validate_json(data.model_dump_json())
    assert again == data                     # survives the pydantic converter
    out = PrepareRunOutput(run_id="r1", n_chunks=200, resumed=True, phase="materials",
                           next_chunk=50)
    assert PrepareRunOutput.model_validate_json(out.model_dump_json()) == out


@pytest.mark.parametrize("extra", [
    {"position": {"run_id": "r1", "phase": "entries", "next_chunk": 5,
                  "n_chunks": 9}},
    {"phase": "entries"},
    {"upload_id": "someone-elses-upload"},
])
def test_users_cannot_set_internal_fields(entry_point, monkeypatch, extra):
    """No internal field in the form NOMAD generates, and a submission that
    adds one is refused by NOMAD's own validation (validate_action_arg)."""
    from nomad.actions import plugin_adapter

    from nomad_materials.actions.materials.workflows import MaterialsWorkflow

    schema = plugin_adapter._get_param_schema(MaterialsWorkflow.run,
                                              entry_point=entry_point)
    assert not set(extra) & set(schema["properties"])
    monkeypatch.setattr(plugin_adapter, "get_actions",
                        lambda: {ENTRY_POINT: entry_point})
    with pytest.raises(ValidationError):
        plugin_adapter.validate_action_arg(
            ENTRY_POINT, {"user_id": "u", "pat": PAT, "material_ids": ["m1"], **extra})


def test_options_are_the_pipeline_options(entry_point):
    """Every pipeline option of the action reaches runner.RunOptions."""
    import dataclasses

    from nomad_materials.data_processing.materials_db.runner import RunOptions
    from nomad_materials.pipeline_options import PipelineOptions

    names = {f.name for f in dataclasses.fields(RunOptions)}
    assert names == set(PipelineOptions.model_fields)
    assert names <= set(type(entry_point).model_fields)
    opts = RunOptions.from_mapping(entry_point.model_copy(
        update={"k": 3, "cache_dir": "/x"}).model_dump())
    assert (opts.k, opts.cache_dir, opts.species) == (3, "/x", "all")


# --------------------------------------------------------------------------- #
# material_ids_text: ids pasted as one text
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text, ids", [
    ("m1,m2,m3", ["m1", "m2", "m3"]),
    ("m1 m2\nm3", ["m1", "m2", "m3"]),
    (" m1 ,\n\n m2\t, , m3 \n", ["m1", "m2", "m3"]),          # blanks
    ("m2\nm1\nm2\nm3\nm1", ["m2", "m1", "m3"]),                 # duplicates
    ("fh3UBjhUVm4nxzeRd2JJuqw5oXYa\r\n3agMF_qg_FZ6tNFO72PIbZDgUN86",
     ["fh3UBjhUVm4nxzeRd2JJuqw5oXYa", "3agMF_qg_FZ6tNFO72PIbZDgUN86"]),
])
def test_pasted_ids_are_split_stripped_and_deduplicated(text, ids):
    from nomad_materials.actions.materials.models import MaterialsWorkflowInput

    data = MaterialsWorkflowInput(user_id="u", pat=PAT, material_ids_text=text)
    assert data.material_ids == ids
    assert data.material_ids_text == ""             # moved into material_ids
    assert data.to_config()["material_ids"] == ids  # config.json as before


def test_pasted_ids_give_the_same_config_as_a_list():
    """Same config (and so the same config hash) as the ids given as a list."""
    from nomad_materials.actions.materials.models import MaterialsWorkflowInput

    pasted = MaterialsWorkflowInput(user_id="u", pat=PAT,
                                    material_ids_text="m1, m2\nm3")
    listed = MaterialsWorkflowInput(user_id="u", pat=PAT,
                                    material_ids=["m1", "m2", "m3"])
    assert pasted.to_config() == listed.to_config()
    assert pasted == listed


def test_pasted_ids_survive_the_temporal_round_trip():
    """Serialized (start input, continue-as-new) the input holds the ids in
    material_ids only, and validates again."""
    from nomad_materials.actions.materials.models import MaterialsWorkflowInput

    data = MaterialsWorkflowInput(user_id="u", pat=PAT, material_ids_text="m1 m2")
    again = MaterialsWorkflowInput.model_validate_json(data.model_dump_json())
    assert again == data and again.material_ids == ["m1", "m2"]


@pytest.mark.parametrize("fields, message", [
    ({"material_ids": ["m1"], "material_ids_text": "m2"}, "not in both"),
    ({"material_ids_text": ", ,\n,"}, "holds no material ids"),
    ({"material_ids_text": '["m1", "m2"]'}, "not material ids"),
    ({"material_ids_text": "m1; m2"}, "not material ids"),
    ({"material_ids_text": "m1, ../../x"}, "not material ids"),
    ({"material_ids_text": "x" * 129}, "not material ids"),
    ({}, "required unless resume_run_id"),
    ({"material_ids_text": "   \n  "}, "required unless resume_run_id"),
    ({"material_ids": ["m1"], "material_ids_text": "m1",
      "resume_run_id": "r1"}, "not in both"),
])
def test_id_source_errors(fields, message):
    from nomad_materials.actions.materials.models import MaterialsWorkflowInput

    with pytest.raises(ValidationError, match=message):
        MaterialsWorkflowInput(user_id="u", pat=PAT, **fields)


def test_resume_with_pasted_ids():
    from nomad_materials.actions.materials.models import MaterialsWorkflowInput

    data = MaterialsWorkflowInput(user_id="u", pat=PAT, resume_run_id="r1",
                                  material_ids_text="m1\nm2")
    assert data.material_ids == ["m1", "m2"]


def test_nomad_validates_pasted_ids(entry_point, monkeypatch):
    """NOMAD's own validation of a form submission (validate_action_arg)
    accepts the text field and returns the ids in material_ids."""
    from nomad.actions import plugin_adapter

    monkeypatch.setattr(plugin_adapter, "get_actions",
                        lambda: {ENTRY_POINT: entry_point})
    data = plugin_adapter.validate_action_arg(
        ENTRY_POINT, {"user_id": "u", "pat": PAT, "material_ids_text": "m1,m2\nm1"})
    assert data.material_ids == ["m1", "m2"]
    with pytest.raises(ValidationError, match="not in both"):
        plugin_adapter.validate_action_arg(
            ENTRY_POINT, {"user_id": "u", "pat": PAT, "material_ids": ["m1"],
                          "material_ids_text": "m2"})


def test_the_form_shows_the_text_field_as_a_text_area(entry_point):
    """The schema NOMAD sends to the GUI carries the RJSF hint (the GUI
    extracts 'uiSchema' keys), and the field is a plain string (no anyOf
    type chooser)."""
    from nomad.actions import plugin_adapter

    from nomad_materials.actions.materials.workflows import MaterialsWorkflow

    schema = plugin_adapter._get_param_schema(MaterialsWorkflow.run,
                                              entry_point=entry_point)
    field = schema["properties"]["material_ids_text"]
    assert field["type"] == "string" and "anyOf" not in field
    assert field["uiSchema"]["ui:widget"] == "textarea"


# --------------------------------------------------------------------------- #
# the personal access token, and the run to resume
# --------------------------------------------------------------------------- #
def test_the_pat_reaches_the_worker_and_nothing_else():
    """Temporal's payloads (which NOMAD encrypts) carry it; the action input
    NOMAD stores, the run's config and anything printed do not."""
    from nomad.actions.serialization import _to_dict
    from temporalio.contrib.pydantic import pydantic_data_converter

    from nomad_materials.actions.materials.models import (
        MaterialsWorkflowInput,
        PrepareRunInput,
        StartProcessingInput,
    )

    data = MaterialsWorkflowInput(user_id="u", pat=PAT, material_ids=["m1"])
    for model in (data, PrepareRunInput(run_id="r", workflow_input=data),
                  StartProcessingInput(run_id="r", pat=data.pat)):
        convert = pydantic_data_converter.payload_converter
        [again] = convert.from_payloads(convert.to_payloads([model]), [type(model)])
        pat = getattr(again, "pat", None) or again.workflow_input.pat
        assert pat.get_secret_value() == PAT
        assert PAT not in f"{model} {model!r} {_to_dict(model)}"
    assert PAT not in str(data.to_config())


def test_a_wrong_pat_is_refused_by_the_form_without_showing_it():
    from nomad_materials.actions.materials.models import MaterialsWorkflowInput

    with pytest.raises(ValidationError, match="nomad_pat_") as e:
        MaterialsWorkflowInput(user_id="u", pat="my-password", material_ids=["m1"])
    assert "my-password" not in str(e.value)
    # nor does an error elsewhere show the right one
    with pytest.raises(ValidationError) as e:
        MaterialsWorkflowInput(user_id="u", pat=PAT, material_ids=[], extra=1)
    assert PAT not in str(e.value)
    pasted = MaterialsWorkflowInput(user_id="u", pat=f" {PAT}\n", material_ids=["m1"])
    assert pasted.pat.get_secret_value() == PAT


def test_a_run_can_be_named_by_the_id_of_its_action():
    from nomad_materials.actions.materials.models import MaterialsWorkflowInput

    run = "12345678-1234-4234-8234-123456789abc"
    user = "00000000-0000-4000-8000-000000000001"
    for name in (run, f"{ENTRY_POINT}-{user}-{run}", f" {ENTRY_POINT}-{user}-{run}\n"):
        data = MaterialsWorkflowInput(user_id="u", pat=PAT, resume_run_id=name)
        assert data.resume_run_id == run
