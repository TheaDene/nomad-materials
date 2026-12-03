# Replacing the materials parser by a NOMAD Action

Status 2026-12-03: steps 1–3 done (branch `materials-action`). Steps 4–11 open.

## Approach

The action computes everything and writes one `<material_id>.archive.json`
per material into a **new upload per run**, then starts NOMAD's upload
processing. NOMAD's archive.json parser and `MaterialsEntry.normalize` create
the entries. Entry ids are predictable (`utils.generate_entry_id(upload_id,
mainfile)`), so neighbor links can be written before the entries exist.

Why: NOMAD 2.0.1 has no action helpers for writing entries yet
(`nomad/actions/manager.py` only offers directories, status and signals);
`Upload.process_upload(file_operations=[{'op': 'ADD', ...}])` is the
supported route, and `entries.write_archives` already writes these files.

Decisions (2026-12-03):

1. A new upload per run, created exactly once (see step 7).
2. Form input: `material_ids` + `max_per_material` (+ the other
   `*.materials.json` settings, optional). Asset upload later.
3. Sequential for now, structured for parallelism (`max_parallel`, default 1).
4. The parser stays until the side-by-side comparison on si1k passes, then
   is removed in a separate change.
5. Structure and symmetry per entry from the archive; MatID only as a whole
   fallback (step 4). `normalize` never runs MatID (step 8).
6. Naming as in the NOMAD Actions docs (`nomad_example.actions.myaction:my_action`).
7. `symmetry_engine` and its spglib fallback stay unchanged until the si1k
   comparison has passed.
8. `BaseWorkflowInput` without `upload_id`: follows the installed NOMAD code.
9. No hidden fields in the start input (a user could set them): resume
   position is read from disk.

## Naming

| what | name |
|---|---|
| package | `nomad_materials/actions/materials/{__init__,activities,workflows,models}.py` |
| entry point | `MaterialsActionEntryPoint(ActionEntryPoint)`, instance `materials_action`, `name='MaterialsAction'`, in `actions/materials/__init__.py` |
| pyproject | `materials_action = "nomad_materials.actions.materials:materials_action"` |
| workflow | `MaterialsWorkflow`, type name = entry point id; input `MaterialsWorkflowInput(BaseWorkflowInput)`, output `MaterialsWorkflowOutput` |
| activities | snake_case verb_noun; input model `<ActivityName>Input` in models.py |
| spelling | "neighbor" (American, as in NOMAD and `NearestNeighbor`) in everything the action adds |

Deviations from the docs example, both minimal:

- `BaseWorkflowInput` has only `user_id`. The docs' version also requires
  `upload_id`; this action creates its upload, so there is none to give.
- `actions/materials/__init__.py` imports `ActionEntryPoint` inside
  `workflow.unsafe.imports_passed_through()`. The package is the parent of
  `workflows.py`, so Temporal's sandbox re-imports it for every workflow
  run, and `nomad.config` cannot be imported there (it pulls in httpx, which
  subclasses `urllib.request.Request`: `RestrictedWorkflowAccessError`).
  NOMAD's CPU worker uses the default sandbox and has no pass-through
  setting, so the import itself must be marked. Outside a sandbox the block
  is a no-op. Importing the workflow and activities only in `load()` (as in
  the docs) is done too, but does not solve this on its own: the sandbox
  imports the parent package regardless. Checked by
  `test_workflow_runs_in_the_temporal_sandbox` (fails without the block).

The pipeline internals (`materials_db/neighbours.py`,
`compute_neighbours`, `MaterialsRoot.neighbours`, their log messages) keep
their British spelling; renaming them is a separate change after the
switch-over (step 11).

## Run state and resume

- Every run has a `run_id` (`[A-Za-z0-9_-]{1,64}`: it names a directory).
  All state lives in `action_artifacts_dir()/materials/runs/<run_id>/`, not
  in the per-instance directory, so a later action instance can resume it.
- Optional input `resume_run_id`: continue that run. `material_ids` and the
  settings may then be left out; if given they must match the run. Only the
  run's own user may resume it (`user_id` in config.json).
- `prepare_run` writes `config.json` first: deployment options + run input +
  their hash (settings that change results only; not throttle or timeouts).
  Resuming with a different hash is refused (non-retryable error).
- Every activity skips work whose output already exists. Every file is
  written to `.<name>.tmp` and renamed atomically, so a file that exists is
  complete.
- Temporal carries the material_id list only twice: in the start input and
  in `PrepareRunInput`. `prepare_run` writes `chunks/<i>.json` and returns
  only the number of chunks; every later activity gets `run_id` (and
  `chunk_index`). `continue_as_new` passes a `MaterialsWorkflowInput` with
  only `resume_run_id`; `prepare_run` reads the done markers and returns
  where to continue (`PrepareRunOutput.phase`, `.next_chunk`).
- The start input has no internal fields and refuses unknown keys
  (`extra='forbid'`): NOMAD's API validates the submitted dict against the
  model, so every field is user-settable.

```
action_artifacts_dir()/materials/
  stores/                    shared MaterialsRoot (default cache_dir)
  runs/<run_id>/
    config.json              options + input + config_hash
    chunks/<i>.json          material_ids of chunk i
    fetch/<i>/               fetched entries of chunk i + done marker
    compute/<i>.done.json    records/representatives/MBTR of chunk i written
    neighbors.done.json
    upload.json              {"upload_id": ...}, right after Upload.create
    archives/<i>/*.archive.json
    processing.json          upload processing started / finished
    failures.jsonl           {stage, chunk, material_id, reason}
    result.json
```

## Steps

1. **Plain-Python driver** (done). `materials_db/runner.py`: `RunOptions`
   (the deployment options), `read_config`/`check_config`, `run_materials`
   and the helpers that were parser methods. The parser is a thin wrapper;
   behaviour and log messages unchanged (`tests/test_runner.py`: driver and
   parser give the same entries). The fetch/compute split is step 4.

2. **Action package and entry point** (done, renamed to the docs' naming).
   - `pipeline_options.PipelineOptions`: the pipeline options, shared by the
     parser and the action entry point (one copy of the descriptions).
   - `actions/materials/__init__.py`: `MaterialsActionEntryPoint` = pipeline
     options + `chunk_size`, `max_parallel`, `chunks_per_history`,
     `fetch_min_interval_s`, `activity_timeout_s`, `heartbeat_timeout_s`,
     `max_attempts`, `poll_interval_s`; CPU queue; `materials_action`. Its
     `cache_dir` default (artifacts dir) is applied in step 9.
   - `actions/materials/workflows.py`: skeleton, fails non-retryably.
   - `actions/materials/activities.py`: `ACTIVITIES = []`, planned names.
   - `pyproject.toml`: `materials_action`; extra `cpu-action` (matid,
     dscribe, spglib, scikit-learn, sparse_dot_topn: used so far but never
     declared).
   - Reinstall (`uv pip install -e '.[dev,cpu-action]'`) so that NOMAD sees
     the new entry point.

3. **Models** (done). `actions/materials/models.py`:
   - `BaseWorkflowInput` (`user_id`), `MaterialsWorkflowInput`:
     `material_ids`, `max_per_material`, `query`, `min_samples`,
     `force_recompute`, `ego_graph_two_hops`, `resume_run_id`; unknown keys
     refused. Ids required unless resuming. `to_config()` gives the
     `*.materials.json` dict; defaults equal `MaterialsSettings`.
   - `MaterialsWorkflowOutput`, `Phase`.
   - One input per activity (`RunInput`/`ChunkInput` bases):
     `PrepareRunInput`, `FetchChunkInput`, `ComputeChunkInput`,
     `ComputeNeighborsInput`, `CreateUploadInput`, `BuildEntriesChunkInput`,
     `StartProcessingInput`, `GetProcessingStatusInput`, `FinalizeRunInput`.
   - Outputs: `PrepareRunOutput`, `ChunkOutput`, `GetProcessingStatusOutput`.
   - `tests/actions/test_materials_action.py`: entry point, sandbox, form
     schema, NOMAD's `validate_action_arg`, validation, run_id safety,
     `to_config`, naming, continue-as-new input, no settable internal fields.

4. **Split `process_materials` into fetch and compute.**
   - **fetch** (I/O only; must stay serial in production: shared disk). Index
     query, fingerprint check, then ONE archive read per entry, with one
     `required` spec for:
     `results.properties.structures.structure_conventional` (incl. its
     `wyckoff_sets`), `results.material.symmetry` and
     `run[-1].system[-1].atoms`. No second `run.system` request any more.
     Throttle: `fetch_min_interval_s`. (Check that the API, the oasis source
     and the local download all serve `run[-1].system[-1]` with this spec.)
   - **compute** (CPU only; parallel). Per entry (`run[-1].system[-1].atoms`
     is only MatID's input, never a condition for the archive values):
     - conventional cell, Wyckoff sets and symmetry all in the archive →
       all three from the archive, `structure_source = 'archive'`;
     - any of them missing, atoms present → MatID `SymmetryAnalyzer` on the
       atoms; cell, symmetry AND Wyckoff sets all from MatID (never mixed
       with archive values), `structure_source = 'matid'`;
     - any of them missing and no atoms → `failures.jsonl`, entry skipped;
     - then grouping, representative, record, MBTR.
   - `process_materials` = fetch + compute, so the parser and tests stay.
   - The record's symmetry (`records.make_record`, `symmetry_engine` with
     its spglib fallback) stays as it is until the si1k comparison has
     passed (decision 7). The MatID fallback uses the last system of the
     last run from the same archive read instead of a second `run.system`
     request.
   - Per-material failures go to `failures.jsonl`; a chunk does not fail
     because of one material.

5. **Activities** (idempotent: skip existing output; heartbeats on long
   loops; heavy imports inside the functions).

   | activity | input | does |
   |---|---|---|
   | `prepare_run` | `PrepareRunInput` | run dir, config.json + hash check, chunks, prune orphans → n_chunks |
   | `fetch_chunk` | `FetchChunkInput` | step 4 fetch |
   | `compute_chunk` | `ComputeChunkInput` | step 4 compute |
   | `compute_neighbors` | `ComputeNeighborsInput` | lists to compute + `compute_neighbours` (1 block; blocks later) |
   | `create_upload` | `CreateUploadInput` | skip if upload.json exists; else `Upload.create`, write upload.json at once |
   | `build_entries_chunk` | `BuildEntriesChunkInput` | archives with entry ids of the new upload → `archives/<i>/` |
   | `start_processing` | `StartProcessingInput` | `process_upload(file_operations=ADD archives/)` unless processing.json says started |
   | `get_processing_status` | `GetProcessingStatusInput` | short: upload's processing state → processing.json |
   | `finalize_run` | `FinalizeRunInput` | timing + failures summary → result.json, action log |

   `create_upload` runs after the neighbors, just before the entries: a run
   that fails earlier leaves no empty upload behind.

6. **Workflow.**
   - Phases (`Phase`): materials (fetch serial, compute up to
     `max_parallel` chunks at once) → neighbors → (create_upload) entries →
     processing → finalize.
   - After `chunks_per_history` chunks, `workflow.continue_as_new` with
     `resume_run_id` only; `prepare_run` tells where to continue. All real
     state is on disk, so the history stays small.
   - Upload processing: `start_processing`, then `get_processing_status` +
     `workflow.sleep(poll_interval_s)` until done; no long blocking activity.
   - `start_to_close_timeout`, `heartbeat_timeout`,
     `RetryPolicy(maximum_attempts=max_attempts)`; bad input and
     config-hash mismatch are non-retryable.

7. **Upload per run.** `create_upload` runs once per run: the upload_id is
   stored in `upload.json` right after creation and reused on retry/resume.
   *Replacing a previous run's upload (note, not implemented):* a run may
   name `replaces_upload_id`. Delete the old upload only after the new one
   is fully processed, and only if every material it holds is in the new one;
   otherwise the neighbor links of the remaining entries (entry locations
   store) must be rebuilt first, or they point at deleted entries.

8. **`MaterialsEntry.normalize` only copies and validates.** Today it runs
   MatID's `SymmetryAnalyzer` on the representative structure. Instead
   `build_entries` writes the cell, symmetry, Wyckoff sets and
   `structure_source` (archive/matid) of step 4 into the archive, and
   `normalize` copies them into `results` and checks them (e.g. space group
   number range, cell volume > 0, atoms match the formula); it never runs
   MatID, fetches or computes. Reprocessing must be cheap.

9. **Configuration.** `nomad.yaml`: the parser options move to
   `nomad_materials.actions.materials:materials_action`; `cache_dir` default
   `action_artifacts_dir()/materials/stores` (reachable from every CPU
   worker). Workers: `nomad admin run action-cpu-worker` and the internal
   worker (upload processing runs on Temporal too).

10. **Tests.**
    - Activities idempotent: each run twice gives the same files.
    - Interrupted run + resume gives the same result as an uninterrupted run
      (kill after fetch chunk 1, after compute, after create_upload).
    - Config-hash mismatch on resume is refused.
    - Workflow with `temporalio.testing.WorkflowEnvironment`, mocked
      activities: batching, continue_as_new, polling, failures.
    - Structure source: archive complete → archive values; any part missing
      → all MatID; never mixed.
    - End-to-end si1k in the local Oasis vs the parser, per structure source:
      `matid` entries must be identical to the parser's; for `archive`
      entries the space-group agreement with MatID is reported as a
      statistic (not a failure).

11. **Remove the parser** (separate change, after 10 passes): entry point,
    `parsers/` (whatever is still used moves to `materials_db`), nomad.yaml
    option, parser tests; reprocess the old `*.materials.json` uploads.
