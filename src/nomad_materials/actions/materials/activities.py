"""Activities of the materials action: all I/O and
computation, synchronous (NOMAD's worker runs them in its thread pool).

Every activity
  * takes ``run_id`` (and ``chunk_index``); everything else is read from the
    run directory (run_state.py). Temporal never carries material_id lists
    except into prepare_run. The PAT is the exception: it is in no file, and
    the two activities that write to NOMAD (prepare_run, start_processing)
    get it as input;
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
    FetchChunkInput,
    FinalizeRunInput,
    GetProcessingStatusInput,
    GetProcessingStatusOutput,
    MaterialsWorkflowOutput,
    PrepareRunInput,
    PrepareRunOutput,
    ScheduleOptions,
    StartProcessingInput,
    run_id_of,
)
from nomad_materials.actions.materials.run_state import (
    RunConfigError,
    RunDir,
    config_hash,
    mainfile,
    read_json,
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


def _uploads(ep):
    if UPLOADS is not None:
        return UPLOADS
    from nomad.config import config

    from nomad_materials.actions.materials.uploads import NomadUploads

    return NomadUploads(ep.nomad_api_url or f"{config.api_url()}/v1")


def _make_calc():
    if MAKE_CALC is not None:
        return MAKE_CALC
    from nomad_materials.data_processing.materials_db.pipeline import EntryMBTR

    return EntryMBTR


def _action_running(workflow_id: str) -> bool:
    """Is the action with this id (still) running?"""
    from nomad.actions.manager import get_action_status

    return get_action_status(workflow_id).name == "RUNNING"


def _stores(ep, account_id: str | None = None):
    """The shared stores; ``account_id``: whose entries the links go to."""
    from nomad_materials.data_processing.materials_db.layout import MaterialsRoot

    if ep.cache_dir:
        return MaterialsRoot(Path(ep.cache_dir).expanduser(), account_id)
    return MaterialsRoot(materials_dir() / "stores", account_id)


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

    run = RunDir.find(materials_dir() / "runs", run_id)
    log = _Log()
    return run, log, PipelineTimer(), time.perf_counter()


# --------------------------------------------------------------------------- #
# activities
# --------------------------------------------------------------------------- #
def _check_user(ep, user_id: str):
    """RunConfigError unless ``user_id`` is one of the entry point's
    ``users`` or in one of its ``groups``. NOMAD's HTTP API checks the same
    when an action is started, with two gaps closed here: without users and
    groups it lets everybody in, and start_action() called by other code
    checks nothing."""
    if not ep.users and not ep.groups:
        raise RunConfigError(
            "nobody may run this action yet: an administrator has to select its "
            "users in nomad.yaml (plugins.entry_points.options."
            f"'{ENTRY_POINT_ID}': users or groups)")
    if user_id in (ep.users or ()):
        return
    if ep.groups:
        from nomad.mongo.groups import MongoUserGroup

        if set(ep.groups) & set(MongoUserGroup.get_ids_by_user_id(user_id)):
            return
    raise RunConfigError(f"user {user_id} is not allowed to run this action")


def prepare_run(data: PrepareRunInput, ep) -> PrepareRunOutput:
    """Before anything else: may the user run the action, and can the PAT do
    what the run needs? New run: check the input, create the run's upload
    (empty: a wrong address or a reached upload limit shows now, not after
    hours of computing), write the chunks, prune deleted materials from the
    shared stores, then config.json. Prepared run (resume, retry, continue as
    new): _resume."""
    from nomad_materials.data_processing.materials_db import runner

    inp, options = data.workflow_input, ep.model_dump()
    _check_user(ep, inp.user_id)
    run, log, timer, t0 = _context(data.run_id, ep)
    # an action that goes on after a retry or continue-as-new has used up some
    # of the PAT's time already: then it only has to be valid
    goes_on = run.prepared and run.config().get("workflow_id") == data.workflow_id
    uploads = _uploads(ep)
    account_id = uploads.account(inp.pat, 0 if goes_on else ep.min_pat_lifetime_h)
    if run.prepared:
        return _resume(run, data, ep, uploads, account_id, log, goes_on=goes_on)
    if not inp.material_ids:
        raise RunConfigError(f"there is no run {run.run_id} to resume")

    run_config = inp.to_config()
    run_options = _run_options(ep)
    settings = run_options.settings(run_config)
    if settings.species == "observed":
        raise RunConfigError("species 'observed' cannot be used for a run")
    client = make_client(run_options, run_config, ep)
    if not run.upload_file.exists():
        write_json(run.upload_file, {"upload_id": uploads.create(
            inp.pat, account_id, f"Materials run {run.run_id}")})
    ids = sorted(set(run_config["material_ids"]))
    chunks = [ids[i:i + ep.chunk_size] for i in range(0, len(ids), ep.chunk_size)]
    for i, chunk in enumerate(chunks):
        write_json(run.chunk_file(i), chunk)
    # deleted materials out of the shared stores (needs the installation's
    # index: source 'oasis'); their neighbors' lists are recomputed later
    stale = runner.prune(_stores(ep, account_id), settings, ids, client,
                         _make_calc(), log.info, log.warning, timer)
    write_json(run.stale_file, sorted(stale))
    write_json(run.config_file, {
        "run_id": run.run_id, "user_id": inp.user_id, "account_id": account_id,
        "workflow_id": data.workflow_id, "run": run_config,
        "options": {k: options.get(k) for k in sorted(options)},
        "config_hash": config_hash(run_config, options),
        "n_chunks": len(chunks), "n_material_ids": len(ids),
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    log.info("materials run prepared", run_id=run.run_id, n_material_ids=len(ids),
             n_chunks=len(chunks), n_pruned_lists=len(stale),
             upload_id=run.upload_id)
    _timed(run, "prepare_run", None, timer, t0)
    return PrepareRunOutput(run_id=run.run_id, n_chunks=len(chunks),
                            phase="materials", next_chunk=0, schedule=_schedule(ep))


def _resume(run: RunDir, data: PrepareRunInput, ep, uploads, account_id: str, log,
            *, goes_on: bool) -> PrepareRunOutput:
    """Where a prepared run continues, after checking that it may: the same
    user, PAT account and configuration. Another action than the one that
    worked on it (``goes_on`` False) takes the run over: not while that one
    is still running, and only if the run's upload can still be written. A
    run whose upload NOMAD failed to process sends its entries again."""
    cfg, inp = run.config(), data.workflow_input
    if cfg["user_id"] != inp.user_id:
        raise RunConfigError(f"run {run.run_id} belongs to another user")
    # without material_ids: continue with the run's own settings
    wanted = inp.to_config() if inp.material_ids else cfg["run"]
    if config_hash(wanted, ep.model_dump()) != cfg["config_hash"]:
        raise RunConfigError(
            f"run {run.run_id} was started with another configuration "
            "(material_ids, settings or deployment options); start a new run")
    if cfg["account_id"] != account_id:
        raise RunConfigError(
            f"the upload of run {run.run_id} belongs to another account than the "
            "personal access token (PAT): use one of the same account")
    if not goes_on:
        before = cfg.get("workflow_id")
        if before and _action_running(before):
            raise RunConfigError(
                f"run {run.run_id} is still being worked on by the action "
                f"{before}: wait for it or stop it first")
        run.reopen_processing()
        if not run.result_file.exists():
            _check_upload(run, uploads.state(run.upload_id), account_id)
        write_json(run.config_file, {**cfg, "workflow_id": data.workflow_id})
        run.resumed_by(run_id_of(data.workflow_id) or run.run_id)
    phase, next_chunk = run.position()
    log.info("resuming materials run", run_id=run.run_id, phase=phase,
             next_chunk=next_chunk, n_chunks=cfg["n_chunks"])
    return PrepareRunOutput(run_id=run.run_id, n_chunks=cfg["n_chunks"], resumed=True,
                            phase=phase, next_chunk=next_chunk, schedule=_schedule(ep))


def _check_upload(run: RunDir, state, account_id: str):
    """RunConfigError if the run's upload can no longer take its entries."""
    problem = ("was deleted" if not state.exists
               else "is published" if state.published
               else "belongs to another account now"
               if state.main_author != account_id else None)
    if problem:
        raise RunConfigError(f"the upload {run.upload_id} of run {run.run_id} "
                             f"{problem}: start a new run")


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
    # the materials that will get an entry: _entry_ids
    write_json(run.with_record_file,
               sorted({m for r in reports for m in r["with_record"]}))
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


def _entry_ids(run: RunDir) -> dict[str, str]:
    """material_id -> the entry id it will have in the run's upload, for every
    material of the run with a record: the entries of every chunk can link to
    those of every other chunk."""
    from nomad import utils

    upload_id = run.upload_id
    return {m: utils.generate_entry_id(upload_id, mainfile(m))
            for m in read_json(run.with_record_file, [])}


def build_entries_chunk(data: BuildEntriesChunkInput, ep) -> ChunkOutput:
    """Step 3 for one chunk: a <material_id>.archive.json per material with
    a record, with the entry id it will have in the run's upload (the
    figures' links), into archives/<material_id>/."""
    from nomad.datamodel import EntryArchive, EntryMetadata

    from nomad_materials.data_processing.materials_db import runner
    from nomad_materials.data_processing.materials_db.entries import write_archives

    run, log, timer, t0 = _context(data.run_id, ep)
    i = data.chunk_index
    if run.entries_done(i).exists():
        done = read_json(run.entries_done(i))
        return ChunkOutput(n_materials=len(done["built"]),
                           n_failed=len(done["no_record"]), skipped=True)
    ids = run.chunk(i)
    # every id is checked before anything is written or deleted
    folders = [run.material_dir(m) for m in ids]
    upload_id, entry_ids = run.upload_id, _entry_ids(run)
    archives = {m: EntryArchive(metadata=EntryMetadata(
        entry_id=entry_ids.get(m), upload_id=upload_id, mainfile=mainfile(m)))
        for m in ids}
    run_options = _run_options(ep)
    settings = run_options.settings(run.config()["run"])
    # the entry ids are recorded for later runs by finalize_run, once NOMAD
    # has processed the entries
    result = runner.write_entries(_stores(ep, run.account_id), settings, _make_calc(),
                                  archives, entry_ids, run_options, _Log(), timer,
                                  record_locations=False)
    for folder in folders:                       # a retry writes the same set
        shutil.rmtree(folder, ignore_errors=True)
    write_archives({m: archives[m] for m in result["built"]}, run.archives_dir,
                   own_folder=True)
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


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _pack(run: RunDir) -> Path:
    """The run's entries as one zip file, as NOMAD extracts it into the
    upload: <material_id>/<material_id>.archive.json."""
    import zipfile

    path = run.path / "entries.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for m in run.built():
            z.write(run.archives_dir / mainfile(m), mainfile(m))
    return path


def start_processing(data: StartProcessingInput, ep) -> GetProcessingStatusOutput:
    """All entries are written: send them to the run's upload, where NOMAD
    processes them. processing.json is marked requested before the call (with
    the upload's last end of processing, to tell a new one from it) and
    started after it, so that a retry after a crash in between does not send
    them twice. Then as get_processing_status."""
    run, log, _, _ = _context(data.run_id, ep)
    proc = read_json(run.processing_file) or {}
    if not proc.get("started"):
        n_entries = len(run.built())
        if not n_entries:                # nothing to send: the upload stays empty
            write_json(run.processing_file, {
                "started": _now(), "finished": _now(), "failed": False,
                "n_entries": 0, "failed_entries": [], "message": "no entries"})
            return get_processing_status._impl(
                GetProcessingStatusInput(run_id=data.run_id), ep)
        uploads, upload_id = _uploads(ep), run.upload_id
        state = uploads.state(upload_id)
        _check_upload(run, state, run.account_id)
        if not (proc.get("requested") and (
                state.processing or state.complete_epoch != proc["complete_before"])):
            archive = _pack(run)
            proc = {"requested": _now(), "complete_before": state.complete_epoch,
                    "n_entries": n_entries}
            write_json(run.processing_file, proc)
            uploads.add_and_process(data.pat, upload_id, archive)
            archive.unlink()
        write_json(run.processing_file, {**proc, "started": _now(),
                                         "started_epoch": time.time()})
        log.info("upload processing started", run_id=run.run_id,
                 upload_id=upload_id, n_entries=n_entries)
    return get_processing_status._impl(GetProcessingStatusInput(
        run_id=data.run_id), ep)


def get_processing_status(data: GetProcessingStatusInput, ep
                          ) -> GetProcessingStatusOutput:
    """Done when NOMAD has ended the processing of the run's upload:
    processing.json gets the outcome, with the entries NOMAD failed to
    process. While not done, ``wait_s`` says when to check again
    (_next_wait)."""
    run, log, _, _ = _context(data.run_id, ep)
    proc = read_json(run.processing_file) or {}
    if not proc.get("started"):
        return GetProcessingStatusOutput(done=False, message="not started")
    if not proc.get("finished"):
        uploads, upload_id = _uploads(ep), run.upload_id
        state = uploads.state(upload_id)
        if not state.exists:
            _check_upload(run, state, run.account_id)
        if state.processing or state.complete_epoch == proc["complete_before"]:
            return GetProcessingStatusOutput(
                done=False, n_entries=proc["n_entries"],
                message=f"{state.n_processed}/{proc['n_entries']} entries processed",
                wait_s=_next_wait(proc, ep))
        failed = state.status == "FAILURE"
        proc = {**proc, "finished": _now(), "nomad_complete_time": state.complete_time,
                "failed": failed,
                "failed_entries": uploads.failed_entries(upload_id)
                if state.n_failed else [],
                "message": "; ".join(map(str, state.errors)) if failed else ""}
        write_json(run.processing_file, proc)
        log.info("upload processed", run_id=run.run_id, upload_id=upload_id,
                 failed=failed, n_failed_entries=len(proc["failed_entries"]))
    return GetProcessingStatusOutput(
        done=True, failed=bool(proc["failed"]), n_entries=proc["n_entries"],
        message=proc["message"])


def _next_wait(proc: dict, ep) -> float:
    """Seconds until the next status check: a tenth of the time the
    processing has run, within poll_min_interval_s..poll_interval_s. The
    end is then noticed within 10 % of the processing time (at most
    poll_interval_s late), with few checks for a long processing."""
    lo, hi = float(ep.poll_min_interval_s), float(ep.poll_interval_s)
    started = proc.get("started_epoch")
    if not started:               # started by an older version: no start time
        return hi
    return round(min(hi, max(lo, 0.1 * (time.time() - started))), 1)


def finalize_run(data: FinalizeRunInput, ep) -> MaterialsWorkflowOutput:
    """Merge the failures (with the entries NOMAD failed to process), record
    the entry ids of the processed ones (links of later runs), sum up, write
    result.json, log the summary."""
    run, log, _, _ = _context(data.run_id, ep)
    if run.result_file.exists():
        return MaterialsWorkflowOutput(**read_json(run.result_file)["output"])
    proc = read_json(run.processing_file) or {}
    failed_entries = proc.get("failed_entries") or []
    if failed_entries:
        write_jsonl(run.failures_file("processing"), [
            {"material_id": Path(e["mainfile"]).name.removesuffix(".archive.json"),
             "entry_id": e["entry_id"], "stage": "processing",
             "reason": "; ".join(e["errors"]) or "processing failed"}
            for e in failed_entries])
    if not proc.get("failed"):
        not_there = {e["entry_id"] for e in failed_entries}
        entry_ids = _entry_ids(run)
        _stores(ep, run.account_id).entries.put_many(
            {"material_id": m, "entry_id": entry_ids[m]} for m in run.built()
            if entry_ids[m] not in not_there)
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
        run_id=run.run_id, upload_id=run.upload_id,
        n_materials=sum(c.get("n_materials", 0) for c in computed),
        n_entries=sum(len(b.get("built", [])) for b in built),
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
            compute_graph_stats, build_entries_chunk, start_processing,
            get_processing_status, finalize_run):
    _act = _defn(_fn)
    _act._impl = _fn          # the plain function (data, ep)
    globals()[_fn.__name__] = _act

# the activities registered on the CPU worker
ACTIVITIES: list = [prepare_run, fetch_chunk, compute_chunk, compute_neighbors,
                    compute_graph_stats, build_entries_chunk, start_processing,
                    get_processing_status, finalize_run]
