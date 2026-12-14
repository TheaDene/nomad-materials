# Replacing the materials parser by a NOMAD Action

Status 2026-12-07: steps 1–9 committed (branch `materials-action`, step 9 =
facbf18); step 10 stage 1
(smoke test, 20 si1k materials) passed; step 9b (Material card) implemented,
not committed, waiting for the GUI check; step 9c (pasted ids in the form)
implemented, not committed; the full si1k comparison, 10a and 11 open.

## Invariants

- A MaterialsEntry writes only into its own data section, plus
  `results.material.elements` (for the periodic-table filter) and one
  topology node (`results.material.topology[0]`) for NOMAD's Material card;
  never `material_id`, `results.method` or material-level symmetry/formulas
  (decisions 2026-12-07; step 9: NOMAD 2.0.1 indexes no list-valued plugin
  quantity, and its Material card reads only results). The search index
  derives `n_elements` and `elements_exclusive` from the elements and shows
  `structural_type`'s default "not processed"; the entry writes none of
  them.
- Source entries, archives and uploads are read-only.
- MaterialsEntries appear only in the materials app (the Entries app
  excepted, by design; the ELN app: see "Before production").
- `normalize` never fetches or computes (no MatID, no spglib, no geometry):
  everything it writes into results is computed by the pipeline and stored
  in `data.resolved_structure` first.

## Scope

Until the si1k comparison (step 10) passes: no new behaviour changes. New
ideas go to "Before production".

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

4. **Split `process_materials` into fetch and compute** (done, committed
   6c313f0).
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
     look like API hits. `DOWNLOAD_REQUIRED` = `ARCHIVE_REQUIRED` (since
     2026-12-07; before, all systems of all runs for the former material-id
     recomputation: such folders are a superset and read the same, tested).
     Folders downloaded without the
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

5. **Activities** (done, committed 2565829).
   `actions/materials/activities.py`, `run_state.py`, `uploads.py`.
   - Synchronous functions (NOMAD's worker runs them in its thread pool),
     Temporal names prefixed `nomad_materials.materials.` (no clash with
     other plugins), one `<Name>Input` each; they take `run_id` (and
     `chunk_index`) and read everything else from the run directory.
   - Each skips work whose done marker exists, writes atomically, and is
     idempotent (tested: every activity twice gives the same files).
   - Heartbeats: NOMAD's `activity_heartbeat` (background thread) for the
     whole activity, every `heartbeat_interval_s` (30 s); plus a heartbeat
     with a message before every rate-limit wait.
   - Errors: `RunConfigError` (another user, changed configuration, unknown
     run, mixed descriptors) → non-retryable `ApplicationError`; everything
     else retryable.
   - Options: the entry point with this installation's nomad.yaml options
     (`config.get_plugin_entry_point`); stores in `cache_dir`, else
     `<action artifacts dir>/materials/stores`; runs in
     `<action artifacts dir>/materials/runs/<run_id>/` (layout in
     `run_state.py`).

   | activity | does |
   |---|---|
   | `prepare_run` | new: chunks (`chunk_size`), prune deleted materials (oasis source) → `stale.json`, then `config.json` with the config hash. Prepared: check user and hash (input without material_ids: the run's own settings), return phase + next chunk from the done markers |
   | `fetch_chunk` | `pipeline.fetch_materials` → `fetch/<i>/fetch.json` |
   | `compute_chunk` | `pipeline.compute_materials` → `compute/<i>.json`, failures |
   | `compute_neighbors` | lists to compute (run's materials + stale) → `compute_neighbours` (1 block) → `neighbors.json` |
   | `create_upload` | upload id = hash of the run id, written to `upload.json` BEFORE `Upload.create`; a retry finds the upload. Then the planned entry id (upload id + mainfile) of every material with a record into the entry-location store, so entries link across chunks |
   | `build_entries_chunk` | `archives/chunk-<i>/<material_id>.archive.json` (= mainfile in the upload), entry ids of the upload; materials without record → failures |
   | `start_processing` | ADD `archives/` to the upload + process, once (`processing.json`; also after a crash between the two: an upload already processing or holding the entries is not started again); no files → finished at once |
   | `get_processing_status` | short; done when NOMAD is not processing and has processed an entry per file, or failed |
   | `finalize_run` | merge `failures/*.jsonl` → `failures.jsonl`, sums, activity seconds → `result.json`; returns `MaterialsWorkflowOutput` |

   - **Rate limits (429)**, `NomadClient`: as in extend_dataset —
     Retry-After, else 5 · 2^(n−1) s up to 120 s, the same request again,
     the waits do not count against `attempts`. Capped per activity by
     `rate_limit_max_wait_s` (entry point, default 1800 s); beyond it
     `RateLimitAPIError`, which Temporal retries after
     `retry_initial_interval_s` (60 s, doubling, at most
     `retry_max_interval_s` 1800 s). The entry point refuses an
     `activity_timeout_s` below twice the cap (default 6 h vs 30 min) and a
     `heartbeat_timeout_s` below three heartbeat intervals.
   - **Index paging**: page-size ladder 5000 → 1000 → 200 on timeouts/5xx
     (`INDEX_PAGE_LADDER`), every page starting at 5000; rate limits do not
     shrink pages. No checkpoint file: the done markers are the resume
     point.
   - **Checkpoint within a chunk: not needed.** `fetch_entries` already
     appends every archive batch to `fetch/<i>/fetched.jsonl` and a retry
     fetches only what is missing; only the index scan of the chunk is
     repeated (seconds). A chunk of 500 materials × 20 entries = 10,000
     archives ≈ 200 requests ≈ 40 min without rate limits.
   - The retry policy and timeouts are applied where the workflow calls the
     activities (step 6).
   - Tests: `tests/actions/test_activities.py` (whole run with links across
     chunks, every activity twice, interrupted after each step and resumed
     = uninterrupted, resume refuses another user / configuration / changed
     deployment options, upload created once also after a crash, processing
     started once, failures collected, names and input models, timeout
     validation, Temporal `ActivityEnvironment`);
     `tests/test_materials_db_api.py` (429 waits, cap, 120 s maximum, page
     ladder).
   - **Downloads for step 10: done.** `local_data/si1k_topology`
     (log `local_data/si1k_topology.download.log`), 2026-12-04 15:07–18:48:
     18,340 archives for 1,000 materials, 404 MB, several 429 waits of
     5–20 min. Made with the larger template (all systems of all runs); read
     with the current `ARCHIVE_REQUIRED` as a superset (checked on 2,000 of
     its archives: one system each, 1,511 archive / 485 MatID / 4 without
     structure). It cannot be extended (download refuses another
     `required`); future downloads use the smaller template. Kept by
     decision 2026-12-07 instead of downloading again. Estimate before the
     start: only the si1k sample, into a
     new folder (e.g. `local_data/si1k_topology`): 1000 materials, 67,119
     index entries, 18,340 archives (≤ 20 per material). Measured on 200 of
     them (live, 2026-12-04): 16.4 KB per archive on average (median
     4.5 KB, max 321 KB) → about 300 MB; 11 s per request of 50 →
     about 70 min of requests, plus the index scan (a few minutes) and the
     rate-limit waits the central API imposes after roughly 11k archives
     (earlier: 5–30 min each), so about 1.5–2.5 h. si10k and alexandria
     later.

6. **Workflow** (done, committed a939565).
   `actions/materials/workflows.py`.
   - `prepare_run` first (with default timeouts); it returns the run size,
     where a resumed run goes on, and the deployment's scheduling options
     (`ScheduleOptions`: max_parallel, chunks_per_history, timeouts,
     retries, poll interval). The workflow cannot read NOMAD's config; an
     activity result is recorded, so replays stay deterministic.
   - New run id: `workflow.uuid4()` (deterministic). Resume: the action is
     started with `resume_run_id`.
   - materials: `fetch_chunk` one chunk at a time, `compute_chunk` of the
     fetched chunks up to `max_parallel` at once, overlapping with the next
     fetch → neighbors → entries: `create_upload`, `build_entries_chunk` up
     to `max_parallel` at once → processing: `start_processing`, then
     `workflow.sleep(poll_interval_s)` + `get_processing_status` until done
     → `finalize_run`.
   - History: after `chunks_per_history` chunks (materials and entries
     together) or 200 status polls, `continue_as_new` with `resume_run_id`
     only; started work is awaited first.
   - Every call: `start_to_close_timeout` (`activity_timeout_s`; 10 min for
     the short ones), `heartbeat_timeout`, `RetryPolicy(initial
     retry_initial_interval_s, ×2, max retry_max_interval_s,
     max_attempts)`, `RunConfigError` non-retryable.
   - Upload processing failed → `finalize_run` still writes result.json,
     then the run fails (`UploadProcessingFailed`, non-retryable).
   - `failure_exception_types=[Exception]`: an error in the workflow code
     fails the run (resumable) instead of Temporal retrying the workflow
     task forever (that is how the first version hung: `workflow.wait`
     returns lists, the code expected sets; fixed).
   - **MatID off the main thread** (found by the workflow tests): MatID's
     `segfault_protect` registers a SIGSEGV handler (not a timeout: spglib
     has segfaulted on invalid cells, MatID turns that into
     `CellNormalizationError`) on every analysis, which only the main thread
     may do; NOMAD runs activities in a thread pool, so every MatID call
     failed there.
   - **Compute in worker processes** (`materials_db/process_pool.py`,
     `pipeline.compute_material`): `compute_chunk` runs every changed
     material (structures incl. MatID, representative, record with
     symmetry, MBTR row) as one task in `compute_processes` long-lived
     `spawn` processes, on their main thread (MatID's handler works) and
     beside the GIL; the activity thread only waits on the pipes (heartbeats
     from the background thread) and writes everything (MatID cache,
     records, MBTR rows via `describe_all`). A material running longer than
     `material_timeout_s` (default 600 s, counted from when a started worker
     gets it) has its worker killed and replaced, is a failure (stage
     compute, "timeout after N s") and the chunk goes on; a worker that
     dies (segfault) likewise. The parser and scripts run the same task
     function in-process (`processes=0`, no timeout). Unchanged materials
     whose MBTR row is missing get it from the workers too
     (`compute_mbtr`, same timeout; a timeout leaves the material without
     row, stage compute, retried next run): no CPU-heavy work runs on the
     activity thread.
   - CPU cores used by compute: `max_parallel × compute_processes`
     (`compute_processes` default 1; for a big worker e.g. `max_parallel`
     1–2 and `compute_processes` = cores). Starting the workers costs ~3 s
     per compute activity (imports), the full test suite 32 s → ~220 s;
     those tests are marked `slow` (`pytest -m "not slow"`: ~25 s).
   - No MatID call outside the worker processes remains, so the
     thread-aware MatID patch (`matid_threads.py`) is gone.
   - **Entries NOMAD failed to process:** `finalize_run` lists them
     (`uploads.failed_entries`: Entry process_status FAILURE) in
     `failures.jsonl` (stage processing, NOMAD's errors) and counts them
     (`n_failed_entries` in the output and result.json).
   - **Material-id check** (`pipeline._check_material_ids`, informational;
     decision 2026-12-07): every sampled entry's archive
     `results.material.material_id` is compared with the material_id it was
     queried for (search index): counts (agree / disagree / missing) and
     one log line per disagreeing material; grouping always uses the
     queried id. No extra request and no computation (the id comes with the
     one archive read). Entries without an archive material_id are only
     counted: NOMAD's id is no longer recomputed (removed:
     `computed_material_ids`, `REPR_SYSTEM_REQUIRED`,
     `fetch_representative_systems`); `material_ids.bulk_material_id` stays
     as a check of the MatID chain.
   - Tests: `tests/actions/test_workflow.py` on Temporal's time-skipping
     test server (downloaded by the SDK), real activities with the fakes of
     `tests/actions/conftest.py`: whole run with max_parallel 1 and 2 and
     polling, continue-as-new chain, unknown run not retried, failed run
     resumed by its run id, failed upload processing, a bug in the
     workflow fails the run (checked: without the guard it hangs). Every
     workflow has a 120 s limit in the tests.

7. **Upload per run** (done: `create_upload`, step 5). The upload is
   created once per run: its id is fixed by the run id (`upload_id_of`) and
   written to `upload.json` before the upload exists, so a retry or resume
   finds it (tested: also after a crash between the two). Left, by design
   not implemented: *replacing a previous run's upload* — a run may name
   `replaces_upload_id`; delete the old upload only after the new one is
   fully processed, and only if every material it holds is in the new one;
   otherwise the neighbor links of the remaining entries (entry locations
   store) must be rebuilt first, or they point at deleted entries.

8. **The MaterialsEntry keeps everything in its own data section**
   (reworked 2026-12-07 after review; not committed, waiting for review).
   - `build_entries` writes `resolved_structure` (section
     `ResolvedStructure`): `structure_source` (archive / matid), conventional
     cell `lattice_vectors` (stored in SI, metres; tested), `labels`,
     `scaled_positions`, space group number/symbol, crystal system, Bravais
     lattice, point group, Hall, prototype name/AFLOW label,
     Strukturbericht, `wyckoff_sets` (`ResolvedWyckoffSet`), and
     `check_problems`.
   - (Step 9 later adds one exception: `results.material.elements`.)
   - `normalize` writes nothing outside the data section: no `results.*`
     (no topology, no material_id, no formula), no symmetry analysis (`matid`
     no longer imported by the schema; tests fail on any MatID or spglib
     call). It only checks `resolved_structure`
     (`materials_db/structure_check.py`: space group in 1..230, known
     elements, Wyckoff indices inside the cell and of their set's element,
     every atom in exactly one Wyckoff set, composition = formula, cell not
     degenerate) and records the problems in `check_problems` with one
     warning. `build_entries_chunk` applies the same checks, and
     `finalize_run` counts them in result.json (`structure_checks`: number,
     by reason, entries) — not as failures.
   - NOMAD itself: `EntryData.normalize` (the base of every data section)
     adds an EMPTY `results` section, and NOMAD's results normalizer an
     empty `results.properties`; nothing else (checked by running our
     *.archive.json through NOMAD's own `nomad.client.parse` +
     `normalize_all`, no services). Metadata: `entry_type =
     MaterialsEntry`, `entry_name` = the file name.
   - The parser-made MaterialsEntries already in the Oasis were normalized
     by the committed code, which wrote `results.material` itself (formula,
     elements, composition, a topology with MatID symmetry; no
     `results.material.material_id`): they show up in NOMAD's element and
     formula searches until they are rebuilt. NOMAD added nothing of its
     own there either.
   - Which NOMAD apps list a MaterialsEntry now (installed config): `entries`
     (all entries: yes), `calculations` (needs
     `results.method.simulation.program_name`: no, before and now), `eln`
     (`quantities` contains `data`: **yes**, every entry with a data
     section), our `materials` app (yes). There is no separate materials
     index in NOMAD 2.0.1; its material searches use `results.material.*`,
     which our entries no longer have. Keeping them out of `entries` and
     `eln` cannot be done from the entry: app configuration only has
     positive `filters_locked`. Options (not implemented): override the
     `eln` app's `filters_locked` in nomad.yaml to the ELN definitions in
     use, or hide/exclude `entries`/`eln` in the Oasis's `ui.apps`.
   - **The Materials app reads `results.material`** (formula column
     `results.material.chemical_formula_iupac`, periodic-table filter and
     widget on `results.material.elements`): with nothing in results these
     stay empty. To switch to the data section (`data.formula`,
     `data.elements` of MaterialsEntry) and check against a running Oasis
     (step 9/10): whether NOMAD's periodic-table menu works on a plugin
     quantity is open.
   - Source entries, archives and uploads are only read (audit: the API
     client sends only search/archive queries; the Oasis source only
     searches and reads archives; the local source only reads files). The
     action writes its run directory, the shared stores and its own upload.
     Symmetry MatID computes for a source entry ends up only in the records
     (stores), the run directory and the MaterialsEntry. Tested: a whole run
     over a write-protected local download folder (every file unchanged), and
     the pipeline over the Oasis source with every NOMAD write method
     (Upload, Entry, StagingUploadFiles) and every non-read method of the
     upload files failing.
   - The data section's own summary (`space_group`, `crystal_system`, …,
     `representative_structure`, `wyckoff_positions`) still comes from the
     record's own symmetry (`symmetry_engine`) until step 10a.
   - Tests: `tests/schema_packages/test_materials_schema_normalize.py`,
     `tests/test_topology_atoms.py` (SI units of the stored cell, nothing in
     results), `tests/actions/test_activities.py` (check problems counted,
     source folder never written), `tests/test_oasis_source.py` (only read).

9. **Configuration** (done 2026-12-07, committed facbf18).
   - Materials app (`apps/__init__.py`): the formula column and the
     formula filter read `data.reduced_formula` (new: reduced, IUPAC order
     as NOMAD's `chemical_formula_iupac`, e.g. `Si`, `SiC`; written by
     `build_entries`); `data.formula` stays the representative cell's Hill
     formula (`Si8`, `C4Si4`), an extra, unselected column "Cell formula".
   - **Element filter** (decision 2026-12-07): NOMAD 2.0.1 indexes only
     scalar plugin quantities (`elasticsearch_extension.
     create_dynamic_quantity_annotation`: `shape != []` → not indexed), and
     the API refuses a whole request naming a non-indexed quantity (422), so
     a periodic table on `data.elements` cannot work. `normalize` therefore
     copies `data.elements` into `results.material.elements` and writes
     nothing else into results (no material_id, composition, topology,
     symmetry, formulas, method); the periodic-table menu item and widget
     read `results.material.elements`. Checked with NOMAD's full
     processing of action-style archive.json entries: the stored archive's
     `results.material` is exactly `{elements}`; the index adds
     `n_elements`, `elements_exclusive` (derived) and `structural_type: not
     processed` (default). App listing unchanged: entries and eln yes,
     calculations no, materials yes. Tests: normalize (exactly the elements;
     none without elements; two elements), `tests/test_processing_oasis.py`
     (the app's locked filter + `results.material.elements:any` finds the
     entries; O finds none), `tests/apps/test_app.py` (every app quantity is
     a scalar data quantity or `results.material.elements`). Other options
     considered and not taken: a scalar chemical system, a text quantity,
     118 per-element scalars, list-valued plugin search quantities from the
     NOMAD team, no element filter.
   - Figure links: this Oasis serves the GUI under `/nomad-oasis/gui/v2`, so
     the default `entry_url` (`/apps/materials/{entry_id}` on the host root)
     is a 404. `nomad.yaml` sets it for the action to
     `http://localhost:8000/nomad-oasis/gui/v2/apps/materials/{entry_id}`
     (the parser's options are unchanged, so its entries keep the 404 links).
   - Oasis source: besides the parser's entries (`EXCLUDED_PARSERS`) every
     entry with `entry_type = MaterialsEntry` is left out
     (`EXCLUDED_ENTRY_TYPES`; the action's entries are parsed by NOMAD's
     archive.json parser, so `parser_name` does not tell them apart).
   - `nomad-FAIR/nomad.yaml` (the Oasis' config, outside this repo):
     `nomad_materials.actions.materials:materials_action` with `source:
     local`, `data_dir: local_data/si1k_topology` (absolute path),
     `chunk_size: 100`, `max_parallel: 1`, `compute_processes: 4`;
     `cache_dir` unset = `<fs.actions>/artifacts/materials/stores`
     (`.volumes/fs/actions/...` under nomad-FAIR), separate from the
     parser's `.materials_cache_oasis`. The parser's options stay.
   - Plugin reinstalled into `venv_nomad_mat` (`pip install -e
     '.[dev,cpu-action]'`; uv is not installed): registers the action's
     entry point.
   - `tests/test_processing_oasis.py` (skipped until the services ran):
     expects the structure in the data section and only the elements in
     `results.material`; it now also processes the built entries as the
     action does (archive.json files, NOMAD's own parser) and searches them.
   - Backup of the Oasis config before step 9:
     `nomad-FAIR/nomad.yaml.before-step9`.

9b. **NOMAD's Material card** (2026-12-07, not committed, waiting for the
    GUI check). The served GUI (`nomad-FAIR/run/gui`, nomad-gui build of
    2026-06-10) shows its "Material" card (topology tree, 3D viewer, tabs
    Composition / Cell / Symmetry; `MaterialViewer`) only for entries with
    `results.material.topology`, and reads nothing else; plugins cannot
    register overview layouts in 2.0.1 (`nomad/layouts/registry.py`:
    "deliberately internal today"). Decision: one topology node.
    - `build_entries` (`entries.topology_node_values`) stores in
      `data.resolved_structure`: cartesian `positions` (scaled positions x
      cell) and the cell in metres, `species` (atomic numbers), `labels`,
      `a, b, c, alpha, beta, gamma, volume` (no densities),
      `chemical_formula_hill` (cell, Si8), `chemical_formula_iupac`
      (reduced, Si), `n_atoms`.
    - `normalize` (`copy_topology_node`) copies them into ONE node:
      `system_id "results/material/topology/0"`, `label "conventional
      cell"`, `structural_type "bulk"`, `atoms` (positions, lattice_vectors,
      `periodic [true, true, true]`, species, labels), `symmetry` (what
      `resolved_structure` has of space group number/symbol, crystal system,
      Bravais lattice, point group, Hall number/symbol, prototype name, AFLOW
      label, Strukturbericht), `cell`, formulas and `n_atoms`. A value
      NOMAD's definition refuses (e.g. a `prototype_name` outside its enum)
      is left out with a warning. Entries built before (no `positions`) get
      no node. Nothing at material level besides `elements`.
    - Tests: results holds exactly these fields; positions and cell in
      metres (angles in radians in NOMAD); node symmetry = resolved
      structure; nothing is computed (inconsistent stored values are copied
      as they are); no material_id/method; NOMAD's full processing adds
      nothing to the stored archive; the Calculations app's locked filter
      finds none of the entries, the Materials app's finds all.
    - The parser-era entries had the same card from a node whose symmetry
      MatID computed during normalize; the node now shows the resolved
      symmetry (archive or MatID, step 4).

9c. **Form: pasted ids** (2026-12-07, not committed, waiting for the GUI
    check). `material_ids_text` (models.py): ids pasted as one text,
    separated by commas, spaces or newlines; split, stripped, blanks and
    duplicates dropped (order kept); a token that is not a material id
    (quotes, brackets, semicolons) is a validation error. The validator moves
    them into `material_ids` and clears the text, so `to_config`,
    config.json, the config hash and continue-as-new see `material_ids` only
    (pipeline unchanged). Exactly one id source, also when resuming:
    `material_ids` and `material_ids_text` together are refused. Shown as a
    multi-line field: `json_schema_extra={'uiSchema': {'ui:widget':
    'textarea'}}`, which the GUI's `extractUiSchema` hands to RJSF; a plain
    string (default '') because an optional string becomes `anyOf`, which
    RJSF shows as a type chooser.
    - **`materials_file` (asset upload): not implemented.** NOMAD 2.0.1's
      backend supports `ActionAssetRef` inputs for actions started from the
      GUI form (`a_start` consumes staged assets; `open_action_asset`), and
      nomad-gui has the upload widget since `6a344960` (2026-06-04, in tags
      v2.0.0 and v2.0.1). But the GUI this Oasis serves is an older build
      (`nomad-FAIR/run/gui`, prepared 2026-06-10, no `actions/assets/upload`
      call, no `_nomad_type`): its form would send the file as an RJSF
      data URL, not an asset ref. NOMAD keeps serving that copy because the
      installed `nomad_gui` 2.0.1 package lacks its `static/` folder (its
      RECORD lists 492 files there), so the copy cannot be refreshed. To
      decide: reinstall `nomad_gui` 2.0.1 and re-prepare `run/gui` (remove
      `run/gui.prepare.stamp`), then implement `materials_file`.
    - Tests: `tests/actions/test_materials_action.py` (mixed separators,
      blanks, duplicates, same config as a list, Temporal round trip, both
      sources refused, bad tokens, NOMAD's `validate_action_arg`, the form
      schema carries the textarea hint and no `anyOf`).

10. **Tests.**
    - **Stage 1, smoke test (2026-12-07, run `99b4f4a7-…`, upload
      `1Xnx3qtxyOtYzwxXedJhU9`):** the first 20 si1k material_ids,
      `max_per_material` 20, the download's query. Started with the code
      path of `POST /actions/{id}/start` (`validate_action_arg` +
      `action_service.a_start`, as the Oasis' only user; no browser was
      available to fill in the GUI form). Workflow COMPLETED in 46 s
      (fetch 7.7 s, compute 7.2 s, neighbors 0.02 s, entries 0.5 s,
      processing 30 s); 20 entries, 0 failures, 0 structure-check
      problems, 0 symmetry disagreements; 11 archive / 9 MatID sources;
      results holds only an empty `properties`; 10 neighbors each, all
      within the run; `knn_nearest_url` 20/20 and figure links 200/200
      point to entries of the upload (`nearest_neighbors[].entry_id` is the
      neighbor's representative *source* entry, by design). The action
      document stays `PENDING` until the API reads its status (NOMAD syncs
      it from Temporal on read) and has no `upload_id` (ours is in
      result.json). Built before `entry_url` was set: its figure links
      are the 404 ones.
    - Activities idempotent: each run twice gives the same files.
    - Interrupted run + resume gives the same result as an uninterrupted run
      (kill after fetch chunk 1, after compute, after create_upload).
    - Config-hash mismatch on resume is refused.
    - Workflow with `temporalio.testing.WorkflowEnvironment`, mocked
      activities: batching, continue_as_new, polling, failures.
    - Structure source: conventional cell complete → archive values;
      otherwise the original → all MatID; neither → failure; never mixed.
    - For step 10a: per material, the summary fields from the record's own
      symmetry (`symmetry_engine`: space group, crystal system, Bravais
      lattice, Wyckoff letters) against the resolved symmetry
      (`resolved_structure`): number of disagreements, by field and by
      structure_source, with examples.
    - End-to-end si1k in the local Oasis vs the parser, per structure source:
      `matid` entries must be identical to the parser's; for `archive`
      entries the space-group agreement with MatID is reported as a
      statistic (not a failure).

10a. **After the si1k comparison: one symmetry.** Records take the
    resolved symmetry (archive or MatID, incl. Wyckoff sets; step 4)
    instead of `records.make_record`'s own `symmetry_engine` computation;
    remove `symmetry_engine` and its spglib fallback (option, settings,
    fingerprint, `_builder.symmetry_and_topology` use). Step 8 copies this
    RESOLVED symmetry, never a record's own.

11. **Remove the parser** (separate change, after 10 passes): entry point,
    `parsers/` (whatever is still used moves to `materials_db`), nomad.yaml
    option, parser tests; reprocess the old `*.materials.json` uploads.

## Services for the Oasis tests and step 10

On this machine (checked 2026-12-07): `nomad-distro-dev` has no NOMAD
checkout (empty submodule) and `uv` is not installed. The Oasis runs from
`venv_nomad_mat` (nomad-lab 2.0.1, this plugin editable) with
`nomad-FAIR/nomad.yaml`, i.e. with `nomad-FAIR` as working directory; its
containers come from `nomad-FAIR/ops/docker-compose/infrastructure`
(existing volumes `infrastructure_nomad_*`).

| service | needed for | start |
|---|---|---|
| MongoDB (27017), Elasticsearch (9200), Temporal (7233, UI 8080) | Oasis tests (mongo, elastic), step 10 (all three) | `cd nomad-FAIR/ops/docker-compose/infrastructure && docker compose up -d mongo elastic temporal` |
| NOMAD app (8000) + internal worker | step 10: API/GUI, upload processing | `cd nomad-FAIR && NOMAD_SERVICES_MODE=development nohup ../nomad-materials/venv_nomad_mat/bin/nomad admin run appworker --dev >> ../nomad-materials/local_data/oasis_logs/appworker.log 2>&1 &` |
| CPU worker | step 10: the action's activities | `cd nomad-FAIR && NOMAD_SERVICES_MODE=development nohup ../nomad-materials/venv_nomad_mat/bin/nomad admin run action-cpu-worker >> ../nomad-materials/local_data/oasis_logs/cpuworker.log 2>&1 &` |

Worker logs: `local_data/oasis_logs/` (git-ignored, appended, survives
reboots; `/tmp` does not). Stop a worker with `kill <pid>` of its `nomad
admin run` process (its child processes end with it).
(With a working nomad-distro-dev: `uv run poe docker`, `uv run poe start`,
`uv run poe cpuworker`.) GUI: http://localhost:8000/nomad-oasis/gui/v2/;
Temporal UI: http://localhost:8080. Oasis tests:
`venv_nomad_mat/bin/python -m pytest tests/test_processing_oasis.py` (they
skip without mongo and elastic). Reinstall the plugin after changing entry
points (`venv_nomad_mat/bin/pip install -e '.[dev,cpu-action]'`) and restart
the workers after code changes.

## Before production (not now)

Extrapolate from si1k to all chemistries (~4.3M materials) before the first
production run:

- non-zeros per MBTR row by number of elements and atoms (si1k: Si-heavy,
  few elements; the k3 term grows with the element combinations);
- storage of the feature store for 4M rows (shards, compaction) and of the
  records, neighbor lists and entry locations;
- `sparse_dot_topn` kNN time against N (blocked, `knn_cost.py` estimate
  from Σ df² plus a timing run), and the memory per block.
- **Served GUI:** this Oasis serves a stale nomad-gui build (`run/gui`,
  2026-06-10) because the installed `nomad_gui` 2.0.1 package has no
  `static/` folder; production must serve the GUI of the installed release
  (step 9c: asset uploads need it).
- **Overview layouts:** ask the NOMAD team for plugin-defined overview
  layouts, or a Material card that can read a path in the data section;
  then the topology node in results (step 9b) could go.
- **App visibility:** NOMAD's ELN app (`quantities` contains `data`)
  lists every MaterialsEntry; app filters can only require values, not
  exclude them. Discuss with the NOMAD team (Oasis configuration left
  unchanged for now).
- **Relative artifact paths:** `fs.actions` is relative in this Oasis
  (`.volumes/fs/actions`), so the run directory, the stores and
  `failures_file` in result.json are relative to the worker's working
  directory; every worker must start in the same directory. Production:
  an absolute `fs.actions` on storage all CPU workers share.
- **Action document `upload_id`:** NOMAD's action record has an
  `upload_id` field the action does not set (the upload is created inside
  the run); whether the GUI links the upload from there: check with the
  NOMAD team.
- **Packaging:** `src/nomad_materials/data_processing/` holds ~7.9 GB of
  research scripts and data next to the pipeline (`materials_db/`). Before
  any release move them out of `src/`, or exclude them from the wheel and
  sdist (setuptools `exclude`/`MANIFEST.in`); locally they are ignored via
  `.git/info/exclude`.
