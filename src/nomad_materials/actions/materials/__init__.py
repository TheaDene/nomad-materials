"""The materials action (NOMAD Actions layout: actions/<action>/{__init__,
activities, workflows, models}.py; entry point ``materials_action``).

``MaterialsAction`` runs the materials pipeline (materials_db/runner.py) on a
Temporal CPU worker and writes one Materials entry per material_id into the
action's fixed upload groups (run_state.py), shared by all runs. It
replaces the parser (parsers/) once the side-by-side comparison passes; see
ACTION_PLAN.md. The workflow and the activities are imported in
``load()`` only.
"""
from nomad.actions import TaskQueue
from pydantic import Field, model_validator
from temporalio import workflow

from nomad_materials.pipeline_options import PipelineOptions

# This package is the parent of workflows.py, so Temporal's workflow sandbox
# imports it again for every workflow run. nomad.config cannot be imported in
# the sandbox (it pulls in httpx, which subclasses urllib.request.Request), so
# it is passed through: the sandbox uses the worker's already imported module.
# Outside a sandbox this is a no-op.
with workflow.unsafe.imports_passed_through():
    from nomad.config.models.plugins import ActionEntryPoint


class MaterialsActionEntryPoint(PipelineOptions, ActionEntryPoint):
    # the pipeline options (symmetry_engine, ..., k, species) come from
    # pipeline_options.PipelineOptions, shared with the parser entry point

    task_queue: str = Field(
        default=TaskQueue.CPU, description='Determines the task queue for this action'
    )
    cache_dir: str | None = Field(
        None,
        description='Shared directory for the MBTR feature store, the materials '
                    'stores and the fetched archives of ALL runs. Must be one '
                    'directory every CPU worker can reach. Unset: '
                    '<action artifacts dir>/materials/stores.',
    )
    graph_stats: bool = Field(
        True,
        description='Graph statistics of the nearest-neighbor graph (in-degree, '
                    'mutual neighbors, uniqueness, the "Position in the Database" '
                    'figure). They need the neighbor lists of ALL materials in '
                    'the stores from one build, so every run then recomputes '
                    'every list (cost grows with the whole store, not the run). '
                    'False: only the lists of the run\'s materials are computed '
                    'and these quantities stay empty.',
    )
    # --- where the entries go ---------------------------------------------- #
    upload_groups: int = Field(
        400, ge=1,
        description='Number of fixed uploads the entries are spread over, shared '
                    'by all runs: a material always goes into the same one, at the '
                    'same path, and keeps its entry id. A run sends only the files '
                    'that changed; NOMAD processes those and re-indexes the groups '
                    'that got one (all entries of such a group). Aim at about '
                    '10,000 materials per group (400 for 4 million). Do not change '
                    'it later: every material would move to new uploads.',
    )
    upload_collection: str = Field(
        'materials',
        description='Name of the set of upload groups (part of their ids and '
                    'names). Another name gives a separate set, e.g. for tests.',
    )
    max_parallel_uploads: int = Field(
        4, ge=1,
        description='Upload groups NOMAD processes at the same time for one run. '
                    'A group is handed to NOMAD as soon as all its entries are '
                    'written, while the others are still being built.',
    )
    # --- how a run is cut up and scheduled --------------------------------- #
    chunk_size: int = Field(
        500, ge=1,
        description='material_ids per chunk. A chunk is the unit of work of the '
                    'fetch, compute and entry activities, and of resuming.',
    )
    max_parallel: int = Field(
        1, ge=1,
        description='Chunks computed at the same time (records, representatives, '
                    'MBTR). Fetching is always one chunk at a time (shared disk). '
                    '1 = everything sequential.',
    )
    compute_processes: int = Field(
        1, ge=1,
        description='Worker processes of one compute_chunk activity: its '
                    'materials (structures, MatID, representative, symmetry, '
                    'MBTR) run there, on their main thread and beside the GIL. '
                    'CPU cores used by compute: max_parallel x compute_processes.',
    )
    material_timeout_s: float = Field(
        600.0, gt=0,
        description='Longest computation of one material. Beyond it its worker '
                    'process is killed and replaced, the material is listed in '
                    'failures.jsonl (stage compute) and the chunk goes on.',
    )
    chunks_per_history: int = Field(
        50, ge=1,
        description='Chunks handled before the workflow continues as new, to keep '
                    'the Temporal event history small.',
    )
    fetch_min_interval_s: float = Field(
        0.0, ge=0,
        description='Minimum seconds between two fetch requests (throttle for the '
                    'NOMAD API or a shared file system). 0 = no throttle.',
    )
    rate_limit_max_wait_s: float = Field(
        1800.0, ge=0,
        description='Total time one activity may wait for the NOMAD API to stop '
                    'rate-limiting (HTTP 429: Retry-After, else exponential up to '
                    '120 s; these waits do not count as failed attempts). Beyond '
                    'it the activity fails with a retryable error and Temporal '
                    'retries it after its backoff.',
    )
    # --- Temporal timeouts and retries ------------------------------------- #
    activity_timeout_s: int = Field(
        6 * 3600, ge=1,
        description='start_to_close timeout of one activity (one chunk), seconds.',
    )
    heartbeat_timeout_s: int = Field(
        600, ge=1,
        description='An activity that sends no heartbeat for this long is '
                    'considered lost and retried, seconds.',
    )
    max_attempts: int = Field(
        3, ge=1,
        description='Attempts per activity before the run fails (Temporal retries '
                    'forever by default). A failed run can be resumed.',
    )
    retry_initial_interval_s: float = Field(
        60.0, gt=0,
        description='First wait before Temporal retries a failed activity; '
                    'doubled for every further attempt.',
    )
    retry_max_interval_s: float = Field(
        1800.0, gt=0,
        description='Longest wait between two attempts of an activity.',
    )
    poll_interval_s: int = Field(
        30, ge=1,
        description='Longest wait between two checks of the upload processing, '
                    'seconds. The wait is a tenth of the time the processing '
                    'has run so far, within poll_min_interval_s and this: the '
                    'run notices the end of a short processing within seconds, '
                    'of a long one within 10 % of its duration.',
    )
    poll_min_interval_s: int = Field(
        2, ge=1,
        description='Shortest wait between two checks of the upload processing, '
                    'seconds.',
    )

    @model_validator(mode='after')
    def _timeouts_leave_room(self):
        """An activity must be able to wait out its whole rate-limit budget
        and still do its work; heartbeats come every heartbeat_interval_s."""
        if self.activity_timeout_s < 2 * self.rate_limit_max_wait_s:
            raise ValueError(
                f'activity_timeout_s ({self.activity_timeout_s}) must be at least '
                f'twice rate_limit_max_wait_s ({self.rate_limit_max_wait_s}): '
                'the waits and the work both fit into one activity')
        if self.heartbeat_timeout_s < 3 * self.heartbeat_interval_s:
            raise ValueError(
                f'heartbeat_timeout_s ({self.heartbeat_timeout_s}) must be at least '
                f'three heartbeat intervals ({self.heartbeat_interval_s} s)')
        return self

    @property
    def heartbeat_interval_s(self) -> float:
        """Seconds between two heartbeats of a running activity."""
        return 30.0

    def load(self):
        from nomad.actions.action import Action

        from nomad_materials.actions.materials.activities import ACTIVITIES
        from nomad_materials.actions.materials.workflows import MaterialsWorkflow

        return Action(
            task_queue=self.task_queue,
            workflow=MaterialsWorkflow,
            activities=list(ACTIVITIES),
        )


materials_action = MaterialsActionEntryPoint(
    name='MaterialsAction',
    description='Runs the materials pipeline for a list of material_ids (entries '
                'from NOMAD, representative structure, MBTR, nearest neighbors) '
                'and writes one Materials entry per material_id into fixed upload '
                'groups (only the entries that changed are processed again).',
)
