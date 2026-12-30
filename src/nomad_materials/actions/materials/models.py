"""Inputs and outputs of the materials workflow and its activities.

NOMAD builds the start form from ``MaterialsWorkflowInput``'s JSON schema
(``user_id`` is hidden and filled with the logged-in user) and validates the
submitted dict against it. Every field of the input is therefore settable by
the user: there are no hidden internal fields, and unknown keys are refused.
Pydantic only (and layout.py, which the entry point imports too): this module
is imported inside the Temporal workflow sandbox.

Temporal never carries material_id lists except once, in the start input and
in ``PrepareRunInput``: prepare_run writes the chunks to the run directory and
every later activity gets only ``run_id`` (and ``chunk_index``). The
workflow continues as new with ``resume_run_id`` only; ``prepare_run`` then
reads from the run directory where to continue (``PrepareRunOutput``).
"""
import re
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    SecretStr,
    StringConstraints,
    model_validator,
)

from nomad_materials.data_processing.materials_db.layout import (
    MATERIAL_ID_MAX_LENGTH,
    MATERIAL_ID_PATTERN,
    is_material_id,
)

# a material_id names folders that are written and deleted: never a path
MaterialId = Annotated[str, StringConstraints(
    strip_whitespace=True, pattern=MATERIAL_ID_PATTERN,
    max_length=MATERIAL_ID_MAX_LENGTH)]
# a run_id names a directory: no path separators or dots
RunId = Annotated[str, StringConstraints(pattern=r'^[A-Za-z0-9_-]{1,64}$')]

# the end of the id NOMAD gives an action: <action id>-<user id>-<uuid>
UUID_AT_END = re.compile(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$')
PAT_PREFIX = 'nomad_pat_'


def run_id_of(workflow_id: str) -> str | None:
    """The run_id of the run an action starts: the uuid its id ends with."""
    match = UUID_AT_END.search(workflow_id)
    return match[0] if match else None


def _short_run_id(value):
    """A run may be named by its action's full id, as NOMAD shows it."""
    return run_id_of(value.strip()) or value if isinstance(value, str) else value


def _check_pat(pat: SecretStr) -> SecretStr:
    value = pat.get_secret_value().strip()
    if not value.startswith(PAT_PREFIX):
        raise ValueError('not a NOMAD personal access token: it has to start '
                         f'with "{PAT_PREFIX}"')
    return SecretStr(value)


# A personal access token. SecretStr: NOMAD leaves it out of the action input
# it stores, and it is never printed. Only the JSON of Temporal's payloads
# (which NOMAD encrypts, except in development mode) carries the value:
# without the serializer the worker would get '**********'.
Pat = Annotated[SecretStr, AfterValidator(_check_pat),
                PlainSerializer(lambda v: v.get_secret_value(), return_type=str,
                                when_used='json')]
# for every model with a Pat: an error message must not quote the input
NO_INPUT_IN_ERRORS = ConfigDict(hide_input_in_errors=True)

# separators between pasted ids: commas and any whitespace (spaces, tabs,
# newlines)
ID_SEPARATORS = re.compile(r'[,\s]+')
# invalid tokens quoted in the error message
MAX_SHOWN_BAD_IDS = 5


def parse_material_ids_text(text: str) -> list[str]:
    """Ids pasted as one text, separated by commas, spaces or newlines:
    split, stripped, blanks dropped, duplicates dropped (first one kept, in
    order). A token that is not a material id (e.g. with quotes or brackets
    from a pasted JSON list) is an error, not silently passed on."""
    ids = list(dict.fromkeys(t for t in ID_SEPARATORS.split(text or '') if t))
    bad = [t for t in ids if not is_material_id(t)]
    if bad:
        shown = ', '.join(repr(t) for t in bad[:MAX_SHOWN_BAD_IDS])
        more = (f' (and {len(bad) - MAX_SHOWN_BAD_IDS} more)'
                if len(bad) > MAX_SHOWN_BAD_IDS else '')
        raise ValueError(
            f'material_ids_text: not material ids: {shown}{more}. Separate the '
            'ids by commas, spaces or newlines, without quotes or brackets.')
    if not ids:
        raise ValueError('material_ids_text holds no material ids')
    return ids

# Phases of a run, in order. Only 'materials' (fetch + compute) and 'entries'
# loop over chunks and can continue as new in the middle.
Phase = Literal['materials', 'neighbors', 'graph_stats', 'entries', 'processing',
                'finalize']


# --------------------------------------------------------------------------- #
# workflow
# --------------------------------------------------------------------------- #
class BaseWorkflowInput(BaseModel):
    """Base of action inputs (NOMAD Actions docs). The docs' version also
    requires ``upload_id``; every run of this action creates its own upload,
    so there is none to give."""
    user_id: str = Field(
        description='The user who starts the action (filled in by NOMAD).',
    )


class MaterialsWorkflowInput(BaseWorkflowInput):
    # a submission with any other key (e.g. a guessed internal field) fails
    model_config = ConfigDict(extra='forbid', **NO_INPUT_IN_ERRORS)

    pat: Pat = Field(
        description='Personal access token (PAT) of the NOMAD account that will '
                    'own the upload and its entries; it may be another account '
                    'than yours. It needs the scopes projects:read and '
                    'projects:write (uploads:read and uploads:write in older '
                    'NOMAD versions), and has to stay valid until the run has '
                    'finished. Also needed to resume a run.',
    )
    material_ids: list[MaterialId] = Field(
        default_factory=list,
        description='NOMAD material_ids to build Materials entries for, one '
                    'per item. Give the ids either here or in '
                    'material_ids_text (not both); required unless '
                    'resume_run_id is given.',
    )
    # a plain string (empty = not given): an optional str would become
    # anyOf [string, null] in the JSON schema, which RJSF renders as a type
    # chooser instead of the text area
    material_ids_text: str = Field(
        '',
        description='The same ids pasted as one text, separated by commas, '
                    'spaces or newlines (duplicates are dropped, order kept). '
                    'Use instead of material_ids, not together with it.',
        # a multi-line text field in NOMAD's action form (RJSF uiSchema,
        # extracted from the JSON schema by the GUI)
        json_schema_extra={'uiSchema': {'ui:widget': 'textarea',
                                        'ui:options': {'rows': 8}}},
    )
    max_per_material: int = Field(
        200, ge=0,
        description='Entries sampled per material (0 = all of them).',
    )
    query: dict[str, Any] = Field(
        default_factory=dict,
        description='Extra NOMAD search filters for the entries of these '
                    'materials, e.g. {"results.material.structural_type": "bulk"}. '
                    'With source "local" it must be the query the folder was '
                    'downloaded with.',
    )
    min_samples: int = Field(
        10, ge=1,
        description='DBSCAN min_samples of the representative selection.',
    )
    force_recompute: bool = Field(
        False,
        description='Compute records and MBTRs again even if the stored ones '
                    'were computed from the same entries and settings.',
    )
    ego_graph_two_hops: bool = Field(
        False,
        description="Also draw the neighbors' neighbors in the nearest-neighbor "
                    'figure of each entry.',
    )
    resume_run_id: Annotated[RunId | None, BeforeValidator(_short_run_id)] = Field(
        None,
        description='Continue this earlier run, in its upload, instead of '
                    'starting a new one: the id of its action as NOMAD shows '
                    'it, or the run_id. material_ids and settings may be left '
                    "out; if given, they must be the run's (refused otherwise).",
    )

    @model_validator(mode='after')
    def _ids_or_resume(self):
        """Exactly one id source (material_ids or material_ids_text), unless
        resuming. Pasted ids are moved into material_ids and the text is
        cleared, so everything downstream (to_config, config.json, config
        hash, continue-as-new) sees material_ids only."""
        if self.material_ids_text.strip():
            if self.material_ids:
                raise ValueError(
                    'give the material ids either in material_ids or in '
                    'material_ids_text, not in both')
            self.material_ids = parse_material_ids_text(self.material_ids_text)
        self.material_ids_text = ''
        if not self.material_ids and not self.resume_run_id:
            raise ValueError('material_ids (or material_ids_text) is required '
                             'unless resume_run_id is given')
        return self

    def to_config(self) -> dict:
        """The run as a *.materials.json dict (runner.check_config /
        RunOptions.settings). Written to the run directory: never the PAT."""
        return {
            'material_ids': list(self.material_ids),
            'max_per_material': self.max_per_material,
            'query': dict(self.query),
            'min_samples': self.min_samples,
            'force_recompute': self.force_recompute,
            'ego_graph_two_hops': self.ego_graph_two_hops,
        }


class MaterialsWorkflowOutput(BaseModel):
    run_id: RunId
    upload_id: str | None = None   # the run's upload
    n_materials: int = 0
    n_entries: int = 0             # entries the run wrote
    n_failed_entries: int = 0      # processed by NOMAD with an error
    n_failures: int = 0
    failures_file: str | None = None


# --------------------------------------------------------------------------- #
# activities: one <ActivityName>Input per activity
# --------------------------------------------------------------------------- #
class RunInput(BaseModel):
    run_id: RunId


class ChunkInput(RunInput):
    chunk_index: int = Field(ge=0)


class PrepareRunInput(RunInput):
    """New run: run_id is the new id. Resume: run_id = resume_run_id.
    ``workflow_id`` is the action that asks (the same after it continues as
    new)."""
    model_config = NO_INPUT_IN_ERRORS

    workflow_id: str = ''
    workflow_input: MaterialsWorkflowInput


class FetchChunkInput(ChunkInput):
    pass


class ComputeChunkInput(ChunkInput):
    pass


class ComputeNeighborsInput(RunInput):
    pass


class ComputeGraphStatsInput(RunInput):
    pass


class BuildEntriesChunkInput(ChunkInput):
    pass


class StartProcessingInput(RunInput):
    model_config = NO_INPUT_IN_ERRORS

    pat: Pat


class GetProcessingStatusInput(RunInput):
    pass


class FinalizeRunInput(RunInput):
    pass


# --------------------------------------------------------------------------- #
# activity outputs (small: counts and states only)
# --------------------------------------------------------------------------- #
class ScheduleOptions(BaseModel):
    """How the workflow schedules the activities: the entry point's options,
    passed by prepare_run (the workflow cannot read NOMAD's config; an
    activity result is recorded in the history, so it stays deterministic).
    Defaults = the entry point's defaults."""
    max_parallel: int = Field(1, ge=1)
    chunks_per_history: int = Field(50, ge=1)
    activity_timeout_s: int = Field(6 * 3600, ge=1)
    heartbeat_timeout_s: int = Field(600, ge=1)
    max_attempts: int = Field(3, ge=1)
    retry_initial_interval_s: float = Field(60.0, gt=0)
    retry_max_interval_s: float = Field(1800.0, gt=0)
    poll_interval_s: int = Field(30, ge=1)
    poll_min_interval_s: int = Field(2, ge=1)


class PrepareRunOutput(BaseModel):
    """The run's size and, for a resumed run, where to continue: the first
    phase not finished and its first chunk not done (read from the done
    markers in the run directory); and how to schedule the activities.
    ``run_id``: the run to work on (the original one when the input named an
    action that had resumed it)."""
    run_id: RunId
    n_chunks: int = Field(ge=0)
    resumed: bool = False
    phase: Phase = 'materials'
    next_chunk: int = Field(0, ge=0)
    schedule: ScheduleOptions = Field(default_factory=ScheduleOptions)


class ChunkOutput(BaseModel):
    """Result of fetch_chunk, compute_chunk and build_entries_chunk."""
    n_materials: int = 0
    n_failed: int = 0
    skipped: bool = False          # output existed already (resume, retry)


class GetProcessingStatusOutput(BaseModel):
    done: bool
    failed: bool = False
    n_entries: int = 0
    message: str = ''
    # seconds until the next check (a tenth of the time processing has run so
    # far, within poll_min_interval_s..poll_interval_s); 0: use poll_interval_s
    wait_s: float = 0.0
