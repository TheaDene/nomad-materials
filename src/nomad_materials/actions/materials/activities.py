"""Activities of the materials action (ACTION_PLAN.md step 5): all I/O and
computation, synchronous (NOMAD's worker runs them in its thread pool).

Every activity
  * takes ``run_id`` (and ``chunk_index``); everything else is read from the
    run directory (run_state.py). Temporal never carries material_id lists
    except into prepare_run;
  * skips work whose output exists (done markers), writes atomically, and so
    is idempotent: a retry or a resumed run repeats nothing that finished;
  * sends heartbeats from a background thread for its whole duration, also
    while it waits for the NOMAD API to stop rate-limiting;
  * turns a RunConfigError (a run that cannot be started or resumed as
    asked) into a non-retryable ApplicationError; everything else is
    retryable (Temporal retries with the entry point's backoff).

Heavy modules (matid, dscribe, spglib, the materials_db pipeline, NOMAD's
processing) are imported inside the functions only. Tests replace
``load_options``, ``materials_dir``, ``make_client``, ``MAKE_CALC`` and
``UPLOADS``.
"""
from __future__ import annotations

import contextlib
import json
import logging
import shutil
import time
from pathlib import Path

from temporalio import activity
from temporalio.exceptions import ApplicationError

from nomad_materials.actions.materials.models import (
    BuildEntriesChunkInput,
    ChunkOutput,
    ComputeChunkInput,
    ComputeGraphStatsInput,
    ComputeNeighborsInput,
    CreateUploadInput,
    CreateUploadOutput,
    FetchChunkInput,
    FinalizeRunInput,
    GetProcessingStatusInput,
    GetProcessingStatusOutput,
    MaterialsWorkflowOutput,
    PrepareRunInput,
    PrepareRunOutput,
    ScheduleOptions,
    StartProcessingInput,
)
from nomad_materials.actions.materials.run_state import (
    RunConfigError,
    RunDir,
    config_hash,
    read_json,
    upload_id_of,
    write_json,
    write_jsonl,
)

ENTRY_POINT_ID = "nomad_materials.actions.materials:materials_action"
# Temporal activity type names: prefixed, so they cannot collide with the
# activities of other plugins registered on the same worker
NAME_PREFIX = "nomad_materials.materials."

MAKE_CALC = None          # MBTR calculator class; None: pipeline.EntryMBTR
UPLOADS = None            # upload backend; None: uploads.NomadUploads()


# --------------------------------------------------------------------------- #
# environment (replaced in tests)
# --------------------------------------------------------------------------- #
def load_options():
    """The action's entry point with this installation's nomad.yaml options."""
    from nomad.config import config

    return config.get_plugin_entry_point(ENTRY_POINT_ID)


def materials_dir() -> Path:
    """<action artifacts dir>/materials: runs/ and (default) stores/."""
    from nomad.actions.manager import action_artifacts_dir

    return Path(action_artifacts_dir()) / "materials"


def make_client(run_options, run_config: dict, ep):
    """The data source of the run, with the rate-limit budget of one activity."""
    client = run_options.make_client(run_config)
    if hasattr(client, "rate_limit_max_wait_s"):
        client.rate_limit_max_wait_s = ep.rate_limit_max_wait_s
        client.on_wait = _rate_limit_heartbeat
    return client


def _rate_limit_heartbeat(seconds: float):
    """A heartbeat that says why the activity is idle (the background
    heartbeat thread keeps it alive during the wait itself)."""
    if activity.in_activity():
        activity.heartbeat(f"NOMAD API rate limit: waiting {seconds:.0f} s")


def _uploads():
    if UPLOADS is not None:
        return UPLOADS
    from nomad_materials.actions.materials.uploads import NomadUploads

    return NomadUploads()


def _make_calc():
    if MAKE_CALC is not None:
        return MAKE_CALC
    from nomad_materials.data_processing.materials_db.pipeline import EntryMBTR

    return EntryMBTR


def _stores(ep):
    from nomad_materials.data_processing.materials_db.layout import MaterialsRoot

    if ep.cache_dir:
        return MaterialsRoot(Path(ep.cache_dir).expanduser())
    return MaterialsRoot(materials_dir() / "stores")


def _run_options(ep):
    from nomad_materials.data_processing.materials_db.runner import RunOptions

    return RunOptions.from_mapping(ep.model_dump())


class _Log:
    """structlog-style logger (``info(msg, **fields)``) over Temporal's
    activity logger, which NOMAD routes into the action's log."""

    def __init__(self):
        self._log = (activity.logger if activity.in_activity()
                     else logging.getLogger("nomad_materials.actions.materials"))

    @staticmethod
    def _text(msg, fields):
        return msg + (" " + json.dumps(fields, default=str)[:4000] if fields else "")

    def info(self, msg, **fields):
        self._log.info(self._text(msg, fields))

    def warning(self, msg, **fields):
        self._log.warning(self._text(msg, fields))

    def error(self, msg, **fields):
        self._log.error(self._text(msg, fields))


@contextlib.contextmanager
def _heartbeats(ep):
    from nomad.actions.heartbeat import activity_heartbeat

    with activity_heartbeat(ep.heartbeat_interval_s):
        yield


def _defn(fn):
    """Temporal activity from ``fn(data, ep)``: loads the options, sends
    heartbeats, makes RunConfigError non-retryable."""
    def run(data):
        ep = load_options()
        with _heartbeats(ep):
            try:
                return fn(data, ep)
            except RunConfigError as exc:
                raise ApplicationError(str(exc), type="RunConfigError",
                                       non_retryable=True) from exc
    run.__name__ = run.__qualname__ = fn.__name__
    run.__doc__ = fn.__doc__
    run.__module__ = fn.__module__
    run.__annotations__ = {"data": fn.__annotations__["data"],
                           "return": fn.__annotations__["return"]}
    return activity.defn(name=NAME_PREFIX + fn.__name__)(run)


def _timed(run: RunDir, name: str, i, timer, t0: float):
    try:
        write_json(run.timing_file(name, i), {
            "seconds": round(time.perf_counter() - t0, 3),
            "summary": timer.summary_fields(),
            # per-item times (per material, per structure), stage -> list
            "items": timer.item_records()})
    except Exception:  # noqa: BLE001  (timing must never fail an activity)
        pass


def _context(run_id: str, ep):
    from nomad_materials.data_processing.materials_db.timing import PipelineTimer

    run = RunDir(materials_dir() / "runs", run_id)
    log = _Log()
    return run, log, PipelineTimer(), time.perf_counter()


# --------------------------------------------------------------------------- #
# activities
# --------------------------------------------------------------------------- #
def prepare_run(data: PrepareRunInput, ep) -> PrepareRunOutput:
    """New run: check the input, write the chunks, prune deleted materials
    from the shared stores, then config.json. Prepared run (resume, retry):
    check user and config hash, and return where it continues."""
    from nomad_materials.data_processing.materials_db import runner

    run, log, timer, t0 = _context(data.run_id, ep)
    inp, options = data.workflow_input, ep.model_dump()
    if run.prepared:
        cfg = run.config()
        if cfg["user_id"] != inp.user_id:
            raise RunConfigError(f"run {run.run_id} belongs to another user")
        # without material_ids: continue with the run's own settings
        wanted = inp.to_config() if inp.material_ids else cfg["run"]
        if config_hash(wanted, options) != cfg["config_hash"]:
            raise RunConfigError(
                f"run {run.run_id} was started with another configuration "
                "(material_ids, settings or deployment options); start a new run")
        phase, next_chunk = run.position()
        log.info("resuming materials run", run_id=run.run_id, phase=phase,
                 next_chunk=next_chunk, n_chunks=cfg["n_chunks"])
        return PrepareRunOutput(n_chunks=cfg["n_chunks"], resumed=True, phase=phase,
                                next_chunk=next_chunk, schedule=_schedule(ep))
    if not inp.material_ids:
        raise RunConfigError(f"there is no run {run.run_id} to resume")

    run_config = inp.to_config()
    run_options = _run_options(ep)
    settings = run_options.settings(run_config)
    if settings.species == "observed":
        raise RunConfigError("species 'observed' cannot be used for a run")
    ids = sorted(set(run_config["material_ids"]))
    chunks = [ids[i:i + ep.chunk_size] for i in range(0, len(ids), ep.chunk_size)]
    for i, chunk in enumerate(chunks):
        write_json(run.chunk_file(i), chunk)
    # deleted materials out of the shared stores (needs the installation's
    # index: source 'oasis'); their neighbors' lists are recomputed later
    client = make_client(run_options, run_config, ep)
    stale = runner.prune(_stores(ep), settings, ids, client, _make_calc(),
                         log.info, log.warning, timer)
    write_json(run.stale_file, sorted(stale))
    write_json(run.config_file, {
        "run_id": run.run_id, "user_id": inp.user_id, "run": run_config,
        "options": {k: options.get(k) for k in sorted(options)},
        "config_hash": config_hash(run_config, options),
        "n_chunks": len(chunks), "n_material_ids": len(ids),
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    log.info("materials run prepared", run_id=run.run_id, n_material_ids=len(ids),
             n_chunks=len(chunks), n_pruned_lists=len(stale))
    _timed(run, "prepare_run", None, timer, t0)
    return PrepareRunOutput(n_chunks=len(chunks), phase="materials", next_chunk=0,
                            schedule=_schedule(ep))


def _schedule(ep) -> ScheduleOptions:
    """The entry point's scheduling options, for the workflow (current
    values: a resumed run may use other ones, they are not in the hash)."""
    return ScheduleOptions(**{k: getattr(ep, k) for k in ScheduleOptions.model_fields})


def fetch_chunk(data: FetchChunkInput, ep) -> ChunkOutput:
    """Fetch half of step 1 for one chunk (I/O only)."""
    from nomad_materials.data_processing.materials_db import pipeline, runner

    run, log, timer, t0 = _context(data.run_id, ep)
    i = data.chunk_index
    ids = run.chunk(i)
    if run.fetch_done(i).exists():
        return ChunkOutput(n_materials=len(ids), skipped=True)
    cfg = run.config()["run"]
    run_options = _run_options(ep)
    settings = run_options.settings(cfg)
    client = make_client(run_options, cfg, ep)
    runner.check_local(client, cfg, settings.max_per_material, log.warning, timer)
    if hasattr(client, "on_request"):
        client.on_request = runner.request_totals(timer)
    fetched = pipeline.fetch_materials(
        client, ids, _stores(ep), settings, work=run.fetch_dir(i), log=log.info,
        warn=log.warning, timer=timer, min_interval_s=ep.fetch_min_interval_s)
    fetched["source"] = (getattr(client, "source", None) or cfg.get("api")
                         or run_options.default_api)
    fetched["not_downloaded"] = list(getattr(client, "not_downloaded", None) or [])
    write_json(run.fetch_done(i), fetched)
    _timed(run, "fetch_chunk", i, timer, t0)
    return ChunkOutput(n_materials=len(ids), n_failed=len(fetched["not_fetched"]))


def compute_chunk(data: ComputeChunkInput, ep) -> ChunkOutput:
    """Compute half of step 1 for one chunk (CPU only): its materials run in
    ``compute_processes`` worker processes, each at most
    ``material_timeout_s``; this thread only waits on them (heartbeats come
    from the background thread)."""
    from nomad_materials.data_processing.materials_db import pipeline

    run, log, timer, t0 = _context(data.run_id, ep)
    i = data.chunk_index
    if run.compute_done(i).exists():
        done = read_json(run.compute_done(i))
        return ChunkOutput(n_materials=done["n_materials"], n_failed=done["n_failures"],
                           skipped=True)
    fetched = read_json(run.fetch_done(i))
    if fetched is None:
        raise RuntimeError(f"chunk {i} of run {run.run_id} is not fetched yet")
    settings = _run_options(ep).settings(run.config()["run"])
    report = pipeline.compute_materials(
        fetched, _stores(ep), settings, work=run.fetch_dir(i), make_calc=_make_calc(),
        source=fetched["source"], log=log.info, warn=log.warning, timer=timer,
        processes=ep.compute_processes, material_timeout_s=ep.material_timeout_s)
    write_jsonl(run.failures_file("compute", i), report["failures"])
    no_record = set(report["no_usable_entries"])
    write_json(run.compute_done(i), {
        "n_materials": report["n_materials"], "n_failures": len(report["failures"]),
        "with_record": [m for m in run.chunk(i) if m not in no_record],
        "with_mbtr": report.get("with_mbtr", []),
        "descriptor_hash": report.get("descriptor_hash"),
        "n_records_written": report["n_records_written"],
        "n_mbtr_computed": report.get("n_mbtr_computed", 0),
        "no_usable_entries": report["no_usable_entries"],
        "symmetry_disagreements": report["symmetry_disagreements"]})
    _timed(run, "compute_chunk", i, timer, t0)
    return ChunkOutput(n_materials=report["n_materials"],
                       n_failed=len(report["failures"]))


def compute_neighbors(data: ComputeNeighborsInput, ep) -> ChunkOutput:
    """Step 2: neighbor lists against all materials in the shared stores.
    With the option graph_stats: the lists of ALL materials, one build (what
    compute_graph_stats needs); else those of the run's materials and of
    those the pruning invalidated."""
    from nomad_materials.data_processing.materials_db import runner
    from nomad_materials.data_processing.materials_db.neighbours import (
        compute_neighbours,
    )

    run, log, timer, t0 = _context(data.run_id, ep)
    if run.neighbors_done.exists():
        done = read_json(run.neighbors_done)
        return ChunkOutput(n_materials=done["n_lists"], skipped=True)
    reports = []
    for i in range(run.n_chunks):
        report = read_json(run.compute_done(i))
        if report is None:
            raise RuntimeError(f"chunk {i} of run {run.run_id} is not computed yet")
        reports.append(report)
    with_mbtr = sorted({m for r in reports for m in r["with_mbtr"]})
    hashes = {r["descriptor_hash"] for r in reports if r.get("descriptor_hash")}
    if len(hashes) > 1:
        raise RunConfigError(f"chunks of run {run.run_id} used different "
                             f"descriptors: {sorted(hashes)}")
    settings = _run_options(ep).settings(run.config()["run"])
    root = _stores(ep)
    n_pool = None
    if ep.graph_stats:
        nb = compute_neighbours(root, settings, query_ids=None, make_calc=_make_calc(),
                                log=log.info, timer=timer)
        n_lists, n_pool = nb["n_query"], nb["n_pool"]
    else:
        query = runner.lists_to_compute(
            root, settings, {"with_mbtr": with_mbtr,
                             "descriptor_hash": next(iter(hashes), None)},
            read_json(run.stale_file, []), log.info, timer)
        n_lists = len(query)
        if query:
            nb = compute_neighbours(root, settings, query_ids=query,
                                    make_calc=_make_calc(), log=log.info, timer=timer)
            n_pool = nb["n_pool"]
    write_json(run.neighbors_done, {"n_lists": n_lists, "n_pool": n_pool,
                                    "n_with_mbtr": len(with_mbtr),
                                    "full": bool(ep.graph_stats)})
    _timed(run, "compute_neighbors", None, timer, t0)
    return ChunkOutput(n_materials=n_lists)


def compute_graph_stats(data: ComputeGraphStatsInput, ep) -> ChunkOutput:
    """Step 2b: in-degree, mutual neighbors, uniqueness and the position of
    every material in the shared stores (graph_stats.py), from the full
    neighbor build of compute_neighbors; build_entries copies them into the
    entries. Without the option graph_stats: nothing (marked skipped)."""
    from nomad_materials.data_processing.materials_db.graph_stats import (
        compute_graph_stats as graph_stats_of,
    )

    run, log, timer, t0 = _context(data.run_id, ep)
    if run.graph_stats_done.exists():
        done = read_json(run.graph_stats_done)
        return ChunkOutput(n_materials=done.get("n_materials", 0), skipped=True)
    nb = read_json(run.neighbors_done)
    if nb is None:
        raise RuntimeError(f"run {run.run_id} has no neighbor lists yet")
    if not ep.graph_stats or not nb.get("full") or not nb.get("n_pool"):
        # option off, or an empty store (nothing to compute from)
        write_json(run.graph_stats_done, {"skipped": True, "n_materials": 0})
        return ChunkOutput(skipped=True)
    settings = _run_options(ep).settings(run.config()["run"])
    # GraphStatsError (another run rebuilt some lists in between) is
    # retryable: by the next attempt that run's build is complete
    summary = graph_stats_of(_stores(ep), settings, make_calc=_make_calc(),
                             log=log.info, timer=timer)
    write_json(run.graph_stats_done, {
        k: summary[k] for k in ("n_materials", "n_unique", "n_typical",
                                "n_representative", "n_with_mutual", "built", "k",
                                "descriptor_hash", "computed")})
    _timed(run, "compute_graph_stats", None, timer, t0)
    return ChunkOutput(n_materials=summary["n_materials"])


def create_upload(data: CreateUploadInput, ep) -> CreateUploadOutput:
    """The run's upload, created exactly once: its id is fixed by the run id
    and written to upload.json BEFORE it is created, so a retry after a
    crash between the two finds the upload instead of making a second.

    Then the entry id every material of the run will have (upload id +
    mainfile) goes into the shared entry-location store, so the entries of
    every chunk can link to the materials of every other chunk."""
    run, log, _, _ = _context(data.run_id, ep)
    uploads = _uploads()
    info = read_json(run.upload_file)
    if info is None:
        info = {"upload_id": upload_id_of(run.run_id), "created": False}
        write_json(run.upload_file, info)
    upload_id = info["upload_id"]
    created = False
    if not uploads.state(upload_id).exists:
        uploads.create(upload_id, run.config()["user_id"],
                       name=f"Materials run {run.run_id}")
        created = True
        log.info("upload created", run_id=run.run_id, upload_id=upload_id)
    info = {**info, "created": True}
    write_json(run.upload_file, info)
    if "locations" not in info:
        n = _stores(ep).entries.put_many(_planned_locations(run, upload_id))
        write_json(run.upload_file, {**info, "locations": n})
    return CreateUploadOutput(upload_id=upload_id, created=created)


def _planned_locations(run: RunDir, upload_id: str):
    """{material_id, entry_id} of every material of the run with a record."""
    from nomad import utils

    for i in range(run.n_chunks):
        done = read_json(run.compute_done(i))
        if done is None:
            raise RuntimeError(f"chunk {i} of run {run.run_id} is not computed yet")
        for m in done["with_record"]:
            yield {"material_id": m,
                   "entry_id": utils.generate_entry_id(upload_id, run.mainfile(i, m))}


def build_entries_chunk(data: BuildEntriesChunkInput, ep) -> ChunkOutput:
    """Step 3 for one chunk: a <material_id>.archive.json per material with
    a record, with the entry ids it will have in the run's upload (the
    figures' links), into archives/chunk-<i>/."""
    from nomad import utils
    from nomad.datamodel import EntryArchive, EntryMetadata

    from nomad_materials.data_processing.materials_db import runner
    from nomad_materials.data_processing.materials_db.entries import write_archives

    run, log, timer, t0 = _context(data.run_id, ep)
    i = data.chunk_index
    if run.entries_done(i).exists():
        done = read_json(run.entries_done(i))
        return ChunkOutput(n_materials=len(done["built"]),
                           n_failed=len(done["no_record"]), skipped=True)
    upload_id = run.upload_id()
    if not upload_id or "locations" not in (read_json(run.upload_file) or {}):
        raise RuntimeError(f"run {run.run_id} has no upload yet")
    ids = run.chunk(i)
    mainfiles = {m: run.mainfile(i, m) for m in ids}
    entry_ids = {m: utils.generate_entry_id(upload_id, f) for m, f in mainfiles.items()}
    archives = {m: EntryArchive(metadata=EntryMetadata(
        entry_id=entry_ids[m], upload_id=upload_id, mainfile=mainfiles[m]))
        for m in ids}
    run_options = _run_options(ep)
    settings = run_options.settings(run.config()["run"])
    result = runner.write_entries(_stores(ep), settings, _make_calc(), archives,
                                  entry_ids, run_options, _Log(), timer)
    out = run.archives_chunk(i)
    shutil.rmtree(out, ignore_errors=True)       # a retry writes the same set
    write_archives({m: archives[m] for m in result["built"]}, out)
    # materials without a record are in the compute failures already; only
    # one that compute gave a record and that is gone now is new here
    had_record = set((read_json(run.compute_done(i)) or {}).get("with_record") or ())
    write_jsonl(run.failures_file("entries", i), [
        {"material_id": m, "entry_id": None, "stage": "entries",
         "reason": "record missing in the store"}
        for m in result["no_record"] if m in had_record])
    # the checks normalize applies again (structure_check): counted in
    # result.json, not failures
    checks = {}
    for m in result["built"]:
        rs = archives[m].data.resolved_structure
        checks[m] = (list(rs.check_problems or []) if rs is not None
                     else ["no resolved structure"])
    write_json(run.entries_done(i), {
        "built": result["built"], "no_record": result["no_record"],
        "check_problems": {m: p for m, p in checks.items() if p}})
    _timed(run, "build_entries_chunk", i, timer, t0)
    log.info("entries written", run_id=run.run_id, chunk=i,
             n_built=len(result["built"]), n_no_record=len(result["no_record"]))
    return ChunkOutput(n_materials=len(result["built"]),
                       n_failed=len(result["no_record"]))


def _archive_files(run: RunDir) -> list[Path]:
    return sorted(run.archives_dir.glob("*/*.archive.json"))


def start_processing(data: StartProcessingInput, ep) -> GetProcessingStatusOutput:
    """Add the run's archives to its upload and start NOMAD's processing,
    once: processing.json marks it started. Returns at once; the workflow
    polls get_processing_status."""
    run, log, _, _ = _context(data.run_id, ep)
    proc = read_json(run.processing_file) or {}
    if not proc.get("started"):
        upload_id = run.upload_id()
        uploads = _uploads()
        state = uploads.state(upload_id) if upload_id else None
        if state is None or not state.exists:
            raise RuntimeError(f"run {run.run_id} has no upload yet")
        for stray in run.archives_dir.rglob(".*.tmp"):    # interrupted writes
            stray.unlink()
        n_files = len(_archive_files(run))
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if n_files == 0:
            write_json(run.processing_file, {"started": now, "finished": now,
                                             "n_files": 0, "message": "no entries"})
        else:
            # started before, but the marker was not written (crash)?
            if not (state.processing or (n_files and state.n_entries >= n_files)):
                uploads.add_and_process(upload_id, str(run.archives_dir))
            write_json(run.processing_file, {"started": now, "n_files": n_files})
            log.info("upload processing started", run_id=run.run_id,
                     upload_id=upload_id, n_files=n_files)
    return get_processing_status._impl(GetProcessingStatusInput(
        run_id=data.run_id), ep)


def get_processing_status(data: GetProcessingStatusInput, ep
                          ) -> GetProcessingStatusOutput:
    """Short: the upload's processing state; done when NOMAD is no longer
    processing and has an entry per archive file (or failed)."""
    run, _, _, _ = _context(data.run_id, ep)
    proc = read_json(run.processing_file) or {}
    if not proc.get("started"):
        return GetProcessingStatusOutput(done=False, message="not started")
    if proc.get("finished"):
        return GetProcessingStatusOutput(
            done=True, failed=bool(proc.get("failed")),
            n_entries=proc.get("n_entries", 0), message=proc.get("message", ""))
    state = _uploads().state(run.upload_id())
    n_files = proc["n_files"]
    failed = state.status == "FAILURE"
    done = not state.processing and (failed or (
        state.status == "SUCCESS" and state.n_processed >= n_files))
    message = "; ".join(map(str, state.errors)) if failed else ""
    if done:
        write_json(run.processing_file, {
            **proc, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "failed": failed, "n_entries": state.n_entries,
            "n_failed_entries": state.n_failed, "message": message})
    return GetProcessingStatusOutput(done=done, failed=failed,
                                     n_entries=state.n_entries, message=message)


def finalize_run(data: FinalizeRunInput, ep) -> MaterialsWorkflowOutput:
    """Merge the failures (with the entries NOMAD failed to process), sum
    up, write result.json, log the summary."""
    run, log, _, _ = _context(data.run_id, ep)
    if run.result_file.exists():
        return MaterialsWorkflowOutput(**read_json(run.result_file)["output"])
    proc = read_json(run.processing_file) or {}
    failed_entries = []
    if proc.get("finished") and proc.get("n_failed_entries"):
        failed_entries = _uploads().failed_entries(run.upload_id())
        write_jsonl(run.failures_file("processing"), [
            {"material_id": Path(e["mainfile"]).name.removesuffix(".archive.json"),
             "entry_id": e["entry_id"], "stage": "processing",
             "reason": "; ".join(e["errors"]) or "processing failed"}
            for e in failed_entries])
    failures = []
    for path in sorted((run.path / "failures").glob("*.jsonl")):
        failures += [json.loads(line) for line in path.read_text().splitlines()
                     if line.strip()]
    failures.sort(key=lambda f: (f.get("stage") or "", f.get("material_id") or "",
                                 f.get("entry_id") or ""))
    write_jsonl(run.all_failures, failures)
    n = run.n_chunks
    computed = [read_json(run.compute_done(i)) or {} for i in range(n)]
    built = [read_json(run.entries_done(i)) or {} for i in range(n)]
    timing: dict = {}
    for path in sorted((run.path / "timing").glob("*.json")):
        name = path.stem.rsplit("-", 1)[0] if path.stem[-1].isdigit() else path.stem
        timing[name] = round(timing.get(name, 0.0)
                             + (read_json(path) or {}).get("seconds", 0.0), 3)
    output = MaterialsWorkflowOutput(
        run_id=run.run_id, upload_id=run.upload_id(),
        n_materials=sum(c.get("n_materials", 0) for c in computed),
        n_entries=int(proc.get("n_entries") or sum(len(b.get("built", []))
                                                  for b in built)),
        n_failed_entries=len(failed_entries),
        n_failures=len(failures), failures_file=str(run.all_failures))
    from nomad_materials.data_processing.materials_db.structure_check import (
        problem_category,
    )

    problems = {m: p for b in built for m, p in (b.get("check_problems") or {}).items()}
    by_reason: dict = {}
    for p in problems.values():
        for reason in {problem_category(x) for x in p}:
            by_reason[reason] = by_reason.get(reason, 0) + 1
    write_json(run.result_file, {
        "output": output.model_dump(), "activity_seconds": timing,
        "processing": proc,
        # entries whose resolved structure fails normalize's checks: built
        # and uploaded (normalize warns), not failures
        "structure_checks": {"n_entries_with_problems": len(problems),
                             "by_reason": dict(sorted(by_reason.items())),
                             "entries": dict(sorted(problems.items()))},
        "symmetry_disagreements": sum(len(c.get("symmetry_disagreements") or [])
                                      for c in computed)})
    log.info("materials run finished", **output.model_dump(),
             activity_seconds=timing)
    return output


# the plain functions, then the Temporal activities made from them
for _fn in (prepare_run, fetch_chunk, compute_chunk, compute_neighbors,
            compute_graph_stats, create_upload, build_entries_chunk, start_processing,
            get_processing_status, finalize_run):
    _act = _defn(_fn)
    _act._impl = _fn          # the plain function (data, ep)
    globals()[_fn.__name__] = _act

# the activities registered on the CPU worker
ACTIVITIES: list = [prepare_run, fetch_chunk, compute_chunk, compute_neighbors,
                    compute_graph_stats, create_upload, build_entries_chunk,
                    start_processing, get_processing_status, finalize_run]
