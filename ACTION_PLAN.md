# Replacing the materials parser by a NOMAD Action

Status 2026-12-04: steps 1–3 committed (branch `materials-action`); step 4
(topology rule + NOMAD 1.0.0 fallback) implemented, not committed, waiting for
review. Steps 5–11 open.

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
5. Both structures from `results.material.topology` (by label): the
   conventional cell (atoms + Wyckoff sets) from the archive, else MatID on
   the "original" as a whole; never mixed. Entries without topology (NOMAD
   1.0.0): MatID on the flagged `run[0].system[-1]` (step 4, 2026-12-04;
   replaces the run[-1].system[-1] / structure_conventional approach).
   `normalize` never runs MatID (step 8).
6. Naming as in the NOMAD Actions docs (`nomad_example.actions.myaction:my_action`).
7. `symmetry_engine` and its spglib fallback stay unchanged until the si1k
   comparison has passed.
8. `BaseWorkflowInput` without `upload_id`: follows the installed NOMAD code.
9. No hidden fields in the start input (a user could set them): resume
   position is read from disk.
10. MBTR stays on the conventional cell; the primitive cell is decided
    later from the si1k timing (step 4).
11. Feature-store key: `mbtr.config_hash` = species, MBTR and filter
    settings, the hand-bumped `DESCRIPTOR_VERSION` and the dscribe version;
    never the nomad-materials package version (tested in
    tests/test_mbtr_k3.py). Per row: entry id + structure hash.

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

4. **Split `process_materials` into fetch and compute** (done, topology
   rule 2026-12-04; not committed, waiting for review).
   - **`pipeline.fetch_materials`** (I/O only; serial in production). Index
     query, fingerprint check, then ONE archive read per entry
     (`nomad_data.ARCHIVE_REQUIRED`): `results.material` (topology: label,
     atoms, `atoms_ref` as the reference string, symmetry incl.
     `wyckoff_sets`; symmetry, material_id, formula, elements) and
     `run[0].system[-1]` (only that system: `is_representative` and atoms).
     No `results.properties.structures`. Nothing is computed.
   - **Why `run[0].system[-1]` and not the resolved `atoms_ref`:** the
     "original" is NOMAD's representative system (`repr_system.atoms`, the
     run[0] system flagged `is_representative`; normalizing/topology.py,
     results.py). A `required` template cannot select "the flagged system".
     With `run[0]` in the template the API also no longer places a resolved
     `atoms_ref` at its index (checked live: the hit's `run[0].system` holds
     only the sliced system), so references cannot be followed by index.
     The original's atoms are therefore: inline, or behind `atoms_ref` if the
     hit holds the target (local data with a sub-template, tests), else
     `run[0].system[-1]` when it is flagged `is_representative` (then it IS
     the original). Cost: one extra system's atoms per entry also for
     entries that take the archive path (~1 kB for a 4-atom cell). Throttle: `fetch_entries(min_interval_s=...)`. Returns a
     plain JSON fetch result; fetched entries stay in the work directory
     (`fetched.jsonl`, `FETCH_VERSION` 3).
   - **Topology entries by label**, not index: "original" (expected
     `[0]`), "conventional cell" (expected `[-1]`). Another position is
     flagged per entry (`topology_order_unexpected`) and logged once per run.
   - **`results.material.symmetry` vs the conventional cell's symmetry**
     (space group number/symbol, fields both have): a disagreement is
     flagged per entry, logged, and listed in the report
     (`symmetry_disagreements`); not resolved (the conventional cell's is
     used).
   - **`pipeline.compute_materials`** (CPU only; parallel), from that result
     and the same work directory. Per entry (`nomad_data.resolve_structure`):
     - conventional cell with atoms AND `symmetry.wyckoff_sets` → cell,
       symmetry and Wyckoff sets from it, `structure_source = 'archive'`;
     - otherwise, an "original" with atoms → MatID on the original atoms;
       cell, symmetry AND Wyckoff sets all from MatID (never mixed),
       `structure_source = 'matid'`; cached per entry with
       `material_ids.cell_method()` (`matid_structures.jsonl`);
     - **no topology at all** (NOMAD 1.0.0) → MatID on
       `run[0].system[-1].atoms` when that system is flagged
       `is_representative` or carries no flag; `structure_source = 'matid'`.
       Flagged `False` (another system is the representative): a failure,
       since one request cannot fetch it (0 of 29 observed). Options if it
       ever matters: a second request for those entries only (all systems'
       flags, then the flagged one), or accept the failure;
     - `matid_input` per entry says which atoms MatID got (topology
       original / run[0].system[-1] (is_representative) / (no flag));
     - neither → a failure, entry skipped;
     - then grouping, representative, record, MBTR.
     Topology positions and lattice vectors are SI (m) → Angstrom.
   - `process_materials` = fetch + compute (the parser and tests use it).
   - Failures do not stop the run: report key `failures`, a list of
     `{material_id, entry_id, stage, reason}` (stages fetch, structure,
     representative, record, material, mbtr). Step 5 writes them to
     `failures.jsonl`.
   - `structure_source` is stored per fetched entry, per resolved entry and
     in the record (`record["structure"]`: `structure_source`, `symmetry`,
     `wyckoff_sets` of the representative entry). `RECORD_VERSION` 5:
     older records are rebuilt on the next run (MBTRs reused where the
     structure is the same).
   - The record's own symmetry (`records.make_record`, `symmetry_engine`
     with its spglib fallback) is unchanged (decision 7).
   - **Sources.** API and Oasis resolve `atoms_ref` themselves (NOMAD's
     RequiredReader). `local_source.prune` does the same for stored data
     (keeps the reference, places the target at its path), so local hits
     look like API hits. `DOWNLOAD_REQUIRED` = `ARCHIVE_REQUIRED` + the
     material-id check's `run[0]` systems. Folders downloaded without the
     topology are refused (`LocalDataError`): **`local_data/si10k`**
     (10,000 materials, 108,844 archives) and **`local_data/alexandria`**
     (100 materials, 2,000 archives) must be downloaded again into new
     folders. (`raw100`, `raw_si100`, `si10k_runs` are not download folders.)
   - **Investigation 1** (live API, the 200 sampled entries of the first 20
     si10k materials, 2026-12-04):

     | nomad_version | entries | processed | archive | matid | none |
     |---|---|---|---|---|---|
     | 1.3.7 | 75 | 2024-10 .. 2024-12 | 75 | 0 | 0 |
     | 1.2.0rc1.dev228 | 69 | 2023-06 | 69 | 0 | 0 |
     | 1.0.0 | 29 | 2021-12 .. 2022-01 | 0 | 0 | 29 |
     | 1.2.1.dev92 | 11 | 2023-09 | 11 | 0 | 0 |
     | 1.2.0rc1.dev171 | 9 | 2023-06 | 9 | 0 | 0 |
     | 1.2.0rc1.dev126 | 4 | 2023-06 | 4 | 0 | 0 |
     | 1.4.2.post3 | 2 | 2026-06 | 2 | 0 | 0 |
     | 1.3.13 | 1 | 2024-12 | 1 | 0 | 0 |

     - Every NOMAD >= 1.2 entry has topology `original, subsystem,
       conventional cell` (labels at the expected positions), the
       conventional cell with atoms and Wyckoff sets: 171 archive.
     - The 29 NOMAD 1.0.0 entries have NO topology at all (but the old
       `results.properties.structures.structure_conventional`): under the
       new rule they are failures. Every one of the 20 materials still has
       other entries.
     - MatID path: 0 entries. No entry has an original without a complete
       conventional cell.
     - "Missing locally, present in the API": the 171 entries that lacked
       `structure_conventional` locally lack it in the API too (newer NOMAD
       writes the topology instead); locally they looked unusable only
       because si10k was downloaded without the topology. 0 entries differ
       in `structure_conventional` between local and API.
     - Symmetry disagreements (material vs conventional cell): 0.
   - **Investigation 2 (MBTR):**
     - Input: the representative entry's conventional cell
       (`EntryMBTR.describe` → `representative_structure_json` → ase.Atoms),
       not the original atoms or a primitive cell.
     - Normalization: dscribe `"l2"`, applied to k2 and k3 separately
       (computed over the structure's own species and mapped into the
       118-element layout, `_l2_global_row`), so every row has |x|^2 = 2.
       The kNN works on these rows unscaled: Euclidean distance, ranked by
       dot product (equal norms), cosine = dot / 2.
     - Original vs conventional cell, 3 representatives (live API): kNN
       distance 0.0000, 0.0000, 0.0019 (cosine 1.0000); for scale, the
       nearest-neighbour distances among the 20 materials are 1.25 .. 2.00
       (median 1.79). L2-normalised periodic MBTR is invariant to the cell
       choice; the 0.0019 is the symmetrisation of the conventional cell.
     - Cache key: per material, a stored row is reused when the
       representative `entry_id` and `structure_key(entry)` (sha256 of
       symbols, cell, frac) match; the store itself is keyed by
       `config_hash` (species, MBTR and filter config, DESCRIPTOR_VERSION,
       dscribe version). Any change of the input structure (another cell
       choice, atom order, a MatID instead of an archive cell) changes the
       key and recomputes the row, even where the MBTR would be the same.
   - **MBTR time on si1k** (1000 representatives' conventional cells from
     `local_data/si10k_runs/si1k_clean`, one process, warm-up excluded,
     2026-12-04): mean 0.37 s, median 0.25 s, p95 1.11 s, max 4.11 s (78
     atoms, 5 elements); 371 s in total; 0 rejected. Time grows about as
     n_atoms^0.68 (mean per atom 33 ms at 1–4 atoms, 16 ms at 33–64):

     | atoms (conventional) | materials | mean s | max s |
     |---|---|---|---|
     | 1–4 | 204 | 0.12 | 0.38 |
     | 5–8 | 153 | 0.20 | 0.55 |
     | 9–16 | 336 | 0.30 | 1.02 |
     | 17–32 | 152 | 0.53 | 1.59 |
     | 33–64 | 132 | 0.74 | 2.73 |
     | 65–128 | 17 | 1.74 | 4.11 |
     | 129–162 | 6 | 1.17 | 1.50 |

     Primitive cell (spglib, `no_idealize`) for comparison: mean 0.25 s,
     247 s in total (−33 %); 421 of 1000 conventional cells are larger than
     the primitive one (median ratio 1.0, max 162 → 64 atoms), and on those
     the time halves (199 s → 93 s). The rows are the same: largest kNN
     distance conventional vs primitive 0.0000. Switching would change
     every `structure_key`, so all rows would be recomputed once (and
     `DESCRIPTOR_VERSION` bumped). Decision later (decision 10).
   - **NOMAD 1.0.0 entries** (the 29 without topology, live API): all VASP
     (19 parsers/vasp, 10 parsers/vaspoutcar), one run each; every one has
     `is_representative` set, on exactly one system, and it is
     `run[0].system[-1]` in 29/29 (9 with one system, 20 with 3..38).
   - **20-material comparison, with the fallback** (same 200 entries, live
     archives, real MBTR) vs the committed code: 200 entries used, 171
     archive + 29 MatID (all via `run[0].system[-1] (is_representative)`),
     0 failures. Same representative, cell and record space group for
     20/20. 17 representatives are archive cells, 3 MatID; where the source
     swapped (committed code: MatID from the representative system; now
     NOMAD's topology cell, and vice versa) the cells are identical.
     (Without the fallback: 29 failures and 5 changed representatives.)
   - **Fetching in `dev_phd/extend_dataset`** (nomad_fetch.py,
     fetch_si_extended.py, fetch_largest_overlap.py, nomad_quality_db.py)
     vs `nomad_api.NomadClient` / `pipeline.fetch_entries`:
     - required: `nomad_fetch` asks `run.system.atoms` of ALL runs and
       systems and picks the last locally (`pick_last_system_atoms`);
       `nomad_quality_db` uses `run.system[-1]` and `calculation[-K:]`
       slices and notes that a second key for the same list next to a
       slice is ignored by the API (the same reason the flags of all systems
       and the atoms of one cannot share a request). Here: `run[0]` (NOMAD's
       results use run[0]) and `system[-1]` only. Taken over: the slice.
     - references: not resolved there (atoms read from run.system); here
       `atoms_ref` is kept as a string (see above).
     - batching: there a failed batch is retried twice in place, then split
       in halves down to single entries, a single bad entry skipped; here
       the batch size is halved on timeouts (down to `min_batch`) and only
       DecodeErrors split down to one entry (cached as skipped). Equivalent
       for our failure modes; not changed.
     - retries / 429: there 429 waits (Retry-After, else exponential up to
       120 s, up to a maximum number of waits) do not count against the
       retry budget; here 429 uses Retry-After or exponential up to 60 s
       within 5 attempts, then RateLimitAPIError (download.py waits
       5..30 min). Worth taking over for long production fetches (step 5).
     - index pagination: there `page_after_value` ordered by entry_id with a
       page-size ladder (5000 → 1000 → 200) on failure and a checkpoint file
       for resuming; here a cursor with a fixed page size and no checkpoint.
       The ladder and the checkpoint fit the `fetch_chunk` activity
       (step 5).
   - Tests: `tests/test_structure_source.py` (rule, labels by position,
     reference following, symmetry disagreement, failures, fetch/compute
     apart), `tests/test_local_source.py` (reference-aware prune, folder
     without topology refused), `tests/test_oasis_source.py`; fakes are
     API-shaped topology archives (`tests/nomad_fakes.py`).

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

9. **Configuration.** The Oasis source must not read the action's own
   entries as source entries: `oasis_source.EXCLUDED_PARSERS` only knows
   the parser; the archive.json entries the action writes need excluding
   too (by their `MaterialsEntry` definition). `nomad.yaml`: the parser options move to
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
    - Structure source: conventional cell complete → archive values;
      otherwise the original → all MatID; neither → failure; never mixed.
    - End-to-end si1k in the local Oasis vs the parser, per structure source:
      `matid` entries must be identical to the parser's; for `archive`
      entries the space-group agreement with MatID is reported as a
      statistic (not a failure).

11. **Remove the parser** (separate change, after 10 passes): entry point,
    `parsers/` (whatever is still used moves to `materials_db`), nomad.yaml
    option, parser tests; reprocess the old `*.materials.json` uploads.
