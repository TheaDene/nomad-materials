"""
Plain-Python driver of the materials pipeline: what the parser
(parsers/materials_parser.py) and the Action (actions/) share, with no NOMAD
parser or Temporal dependency.

``RunOptions`` are the deployment options (the entry point's fields: species,
symmetry engine, cache_dir, source, ...); a run's own settings come from a
``*.materials.json`` dict (``CONFIG_SETTINGS``). ``run_materials`` runs the
three steps of layout.py for one set of material_ids:

    pipeline.process_materials    records + MBTRs (shared stores)
    neighbours.compute_neighbours kNN of these materials
    entries.build_entries         fills the given archives

``logger`` is a structlog-style logger (``logger.info(msg, **fields)``) or
None; all log messages are the ones the parser wrote before this module
existed.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path

from .layout import KNN_K

CENTRAL_API = "https://nomad-lab.eu/prod/v1/api/v1"
# material ids quoted in a warning
MAX_SHOWN_IDS = 10
DEFAULT_ENTRY_URL = "/apps/materials/{entry_id}"

# Settings in a *.materials.json (layout.MaterialsSettings fields); the
# deployment options fix the others (species, symmetry engine, entry options).
# k is fixed by the deployment too (one k for every kNN-derived quantity).
CONFIG_SETTINGS = ("max_per_material", "query", "min_samples",
                   "force_recompute", "ego_graph_two_hops")


def read_config(path) -> dict | None:
    """The config dict, or None if the file is not a valid materials config."""
    try:
        cfg = json.loads(Path(path).read_text())
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return check_config(cfg)


def check_config(cfg) -> dict | None:
    """``cfg`` if it is a valid materials config (a non-empty material_ids
    list of strings), else None."""
    ids = cfg.get("material_ids") if isinstance(cfg, dict) else None
    if not (isinstance(ids, list) and ids
            and all(isinstance(m, str) and m for m in ids)):
        return None
    return cfg


def entry_url_of(template: str | None):
    """url_of(entry_id) for the figures' links, from the ``entry_url``
    template; None (no links) for an empty template."""
    if not template:
        return None

    def url_of(entry_id: str) -> str:
        return template.format(entry_id=entry_id)
    return url_of


@dataclasses.dataclass(frozen=True)
class RunOptions:
    """Deployment options of the pipeline (the parser's and the action's
    entry point fields; descriptions there)."""
    symmetry_engine: str = "auto"
    knn_descriptor: str = "auto"
    max_neighbors: int = 0
    store_knn_config: bool = True
    entry_url: str | None = DEFAULT_ENTRY_URL
    source: str = "auto"
    api: str | None = None
    data_dir: str | None = None
    cache_dir: str | None = None
    k: int = KNN_K
    species: str = "all"

    @classmethod
    def from_mapping(cls, values: Mapping) -> RunOptions:
        """From an entry point's dict; unknown keys are ignored, empty values
        get the defaults (as the parser always did)."""
        names = {f.name for f in dataclasses.fields(cls)}
        v = {key: val for key, val in values.items() if key in names}
        if "max_neighbors" in v:
            v["max_neighbors"] = int(v["max_neighbors"])
        if "store_knn_config" in v:
            v["store_knn_config"] = bool(v["store_knn_config"])
        if "k" in v:
            v["k"] = int(v["k"] or KNN_K)
        if "source" in v:
            v["source"] = v["source"] or "auto"
        if "api" in v:
            v["api"] = v["api"] or None
        return cls(**v)

    @property
    def default_api(self) -> str:
        return self.api or CENTRAL_API

    def settings(self, cfg: dict):
        """layout.MaterialsSettings from these options and the config dict
        (CONFIG_SETTINGS only)."""
        from .layout import MaterialsSettings
        return MaterialsSettings.from_dict({
            "species": self.species, "symmetry_engine": self.symmetry_engine,
            "knn_descriptor": self.knn_descriptor, "max_neighbors": self.max_neighbors,
            "store_knn_config": self.store_knn_config, "k": self.k,
            **{key: cfg[key] for key in CONFIG_SETTINGS if key in cfg}})

    def make_client(self, cfg: dict):
        """Where the material entries are read from: the installation itself
        ('oasis'), the local data_dir ('local', no network), or the NOMAD API
        ('api'); 'auto' = 'local' if data_dir is set, else 'api'."""
        source = self.source
        if source == "auto":
            source = "local" if self.data_dir else "api"
        if source == "oasis":
            from .oasis_source import NomadInternalSource
            return NomadInternalSource()
        if source == "local":
            if not self.data_dir:
                raise ValueError("source='local' needs data_dir on the entry point")
            from .local_source import LocalArchiveSource
            return LocalArchiveSource(self.data_dir)
        if source != "api":
            raise ValueError(f"unknown source {source!r} (auto, api, local, oasis)")
        from .nomad_api import NomadClient
        return NomadClient(cfg.get("api") or self.default_api)


# --------------------------------------------------------------------------- #
# helpers of run_materials
# --------------------------------------------------------------------------- #
def work_key(path) -> str:
    """Name of the persistent work directory of a config file in cache_dir."""
    return hashlib.sha1(str(Path(path).resolve()).encode()).hexdigest()[:16]


def open_work_dir(cache_dir: str | None, key: str, logger=None, timer=None):
    """(work directory context, shared directory or None).

    The work directory (fetched archives) is ``cache_dir/<key>`` when
    cache_dir is set and writable, else temporary (a cache problem never fails
    the processing). The shared directory is cache_dir itself: the MBTR
    feature store and the materials stores of all runs; None without a usable
    cache_dir (then the stores live in the work directory and only hold this
    run's materials)."""
    if not cache_dir:
        if timer is not None:
            timer.count_warning("cache_dir not set")
        if logger is not None:
            logger.warning("cache_dir is not set on the parser entry point: "
                           "nearest neighbours are only searched among the "
                           "material_ids of this file")
        return tempfile.TemporaryDirectory(prefix="nomad-materials-"), None
    shared = Path(cache_dir).expanduser()
    path = shared / key
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write-test"
        probe.write_text("")
        probe.unlink()
    except OSError as exc:
        if timer is not None:
            timer.count_warning("cache_dir not usable")
        if logger is not None:
            logger.warning(f"cache_dir {cache_dir} is not usable ({exc}); "
                           "running without cache: nearest neighbours are only "
                           "searched among the material_ids of this file")
        return tempfile.TemporaryDirectory(prefix="nomad-materials-"), None

    class _Keep:                            # same interface as TemporaryDirectory
        def __enter__(self_):
            return str(path)

        def __exit__(self_, *exc):
            return False
    return _Keep(), shared


def check_local(client, cfg, max_per_material, warn, timer):
    """Warnings for a config that asks for more than the local folder has."""
    manifest = getattr(client, "manifest", None)
    if manifest is None:
        return
    if cfg.get("api"):
        timer.count_warning("api in config file ignored (local data)")
        warn(f"'api' in the config file is ignored: entries are read from the "
             f"local folder {client.root}")
    have = int(manifest.get("max_per_material", 0))
    if have and (max_per_material == 0 or max_per_material > have):
        timer.count_warning("max_per_material above the local data")
        warn(f"max_per_material={max_per_material}, but {client.root} holds at "
             f"most {have} entries per material: the rest count as not returned")


def warn_ignored_settings(cfg: dict, options: RunOptions, warn, timer):
    """'species' and 'k' in a config file are ignored: both are fixed by the
    deployment so that the materials of all runs are comparable."""
    if "species" in cfg and cfg["species"] != options.species:
        # a per-file species list would give the file its own feature
        # store, and its materials would never meet those of other files
        timer.count_warning("species in config file ignored")
        warn(f"'species' in the config file is ignored: the species list is "
             f"fixed by the parser entry point ({options.species!r}) so that "
             "materials of all files are comparable")
    if "k" in cfg and cfg["k"] != options.k:
        # one k for every kNN-derived quantity of all files
        timer.count_warning("k in config file ignored")
        warn(f"'k' in the config file ({cfg['k']}) is ignored: k is fixed by "
             f"the parser entry point (k = {options.k}) so that all neighbour "
             "lists and kNN quantities use the same k")


def lists_to_compute(root, settings, report, stale, log, timer) -> set:
    """Materials of this run whose neighbour list must be computed now.

    After a full run over all materials (graph_stats.py), its lists are
    kept: same k, and the material's record not rebuilt since (a changed
    MBTR always comes with a rebuilt record). Their entries then carry
    knn_built == knn_graph_built. Everything else is computed against
    the current pool, plus the lists the pruning invalidated."""
    ids = set(report.get("with_mbtr") or ())
    full = (root.graph_stats_meta(report["descriptor_hash"]).get("built")
            if ids and report.get("descriptor_hash") else None)
    keep = set()
    if full:
        lists = root.neighbours(report["descriptor_hash"]).get_many(ids)
        records = root.records.get_many(ids)
        keep = {m for m in ids
                if (lists.get(m) or {}).get("built") == full
                and (lists.get(m) or {}).get("k") == settings.k
                # whole seconds: built_at has no fraction
                and str((records.get(m) or {}).get("built_at", "~"))[:19]
                <= full[:19]}
        if keep:
            log(f"{len(keep)} neighbour lists kept from the full run of {full}")
    timer.counts["neighbour_lists_from_full_run"] = len(keep)
    return (ids - keep) | set(stale)


def prune(root, settings, ids, client, make_calc, log, warn, timer, *,
          removed: set | None = None) -> set:
    """Remove materials whose entry was deleted from the shared stores
    (maintenance.orphaned_materials); returns the materials whose
    neighbour lists must be recomputed, and adds the removed ones to
    ``removed`` (if given). Needs a client that can see the installation's
    index (source 'oasis'); otherwise nothing is pruned."""
    from .maintenance import orphaned_materials, prune_materials

    exists = getattr(client, "existing_entries", None)
    if exists is None:
        return set()
    with timer.stage("prune") as t:
        orphans = orphaned_materials(root, ids, exists)
        stale = prune_materials(root, settings, orphans, make_calc=make_calc)
        if removed is not None:
            removed.update(orphans)
        t.update(n_pruned=len(orphans), n_stale_neighbour_lists=len(stale))
    if orphans:
        timer.count_warning("materials pruned from the shared stores")
        warn(f"removed {len(orphans)} material(s) whose entry no longer exists "
             f"from the shared stores: "
             f"{', '.join(sorted(orphans)[:MAX_SHOWN_IDS])}"
             + (" ..." if len(orphans) > MAX_SHOWN_IDS else "")
             + f"; recomputing {len(stale)} neighbour list(s) that named them")
    return stale


def request_totals(timer) -> Callable:
    """on_request callback for a client: totals per endpoint (requests, hits,
    bytes, duration) for the timing summary; individual requests are not
    logged."""
    def on_request(**fields):
        acc = timer.counts.setdefault("api", {}).setdefault(
            f"{fields['endpoint']} ({fields['required']})"
            if fields["endpoint"] != "entries/query" else "entries/query",
            {"n_requests": 0, "n_hits": 0, "response_bytes": 0, "duration_s": 0.0})
        acc["n_requests"] += 1
        acc["n_hits"] += fields["n_hits"]
        acc["response_bytes"] += fields["response_bytes"]
        acc["duration_s"] += fields["duration_s"]
    return on_request


def write_entries(root, settings, make_calc, archives, entry_ids, options, logger,
                  timer):
    """entries.build_entries into ``archives`` ({material_id: archive}), with
    a warning per material that has no record."""
    from .entries import build_entries

    result = build_entries(root, settings, archives, entry_ids=entry_ids,
                           make_calc=make_calc, url_of=entry_url_of(options.entry_url),
                           logger=logger, timer=timer)
    for mid in result["no_record"]:
        timer.count_warning("no usable entries for material_id")
        if logger is not None:
            logger.warning(
                "no usable entries for this material_id in NOMAD "
                "(none found, or no conventional cell from NOMAD or MatID)",
                data=dict(material_id=mid))
    return result


def log_timing_summary(logger, timer):
    """One INFO log ``pipeline timing summary`` with all timings. Never
    raises: timing must not fail a run."""
    try:
        if logger is not None:
            logger.info("pipeline timing summary", **timer.summary_fields())
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.warning("pipeline timing summary failed", error=str(exc))


# --------------------------------------------------------------------------- #
# the whole pipeline for one config
# --------------------------------------------------------------------------- #
def run_materials(options: RunOptions, cfg: dict, *, key: str,
                  make_client: Callable | None = None,
                  archives: dict | None = None, entry_ids: dict | None = None,
                  make_calc: Callable | None = None, logger=None, timer=None) -> dict:
    """Records, MBTRs, neighbour lists and entries for ``cfg["material_ids"]``.

    options    deployment options
    cfg        a valid materials config (check_config)
    make_client  make_client(cfg) -> a MaterialsDataSource; default
               options.make_client (tests pass a fake)
    key        name of the persistent work directory in cache_dir (work_key)
    archives   {material_id: EntryArchive} to fill (missing ones are skipped)
    entry_ids  {material_id: entry_id} of these archives (neighbour links)
    Returns the process_materials report."""
    from .layout import MaterialsRoot
    from .neighbours import compute_neighbours
    from .pipeline import EntryMBTR, process_materials
    from .timing import PipelineTimer

    timer = timer if timer is not None else PipelineTimer()
    ids = sorted(set(cfg["material_ids"]))

    def log(msg):
        if logger is not None:
            logger.info(msg)

    def warn(msg):
        if logger is not None:
            logger.warning(msg)

    settings = options.settings(cfg)
    log(f"materials query max_per_material={settings.max_per_material}"
        + (" force_recompute" if settings.force_recompute else ""))
    warn_ignored_settings(cfg, options, warn, timer)
    make_calc = make_calc or EntryMBTR
    # same as `with open_work_dir(...) as work:`, split so that creating
    # and removing the (temporary) directory are timed as stages. The
    # directory stays until the entries are built: without cache_dir the
    # stores live in it.
    with timer.stage("work_dir", cached=bool(options.cache_dir)):
        work_dir, shared = open_work_dir(options.cache_dir, key, logger, timer)
        work = work_dir.__enter__()
    try:
        client = (make_client or options.make_client)(cfg)
        check_local(client, cfg, settings.max_per_material, warn, timer)
        if hasattr(client, "on_request"):
            client.on_request = request_totals(timer)
        root = MaterialsRoot(shared or Path(work) / "stores")
        stale = prune(root, settings, ids, client, make_calc, log, warn,
                      timer) if shared else set()
        report = process_materials(
            client, ids, root, settings, work=Path(work), make_calc=make_calc,
            source=(getattr(client, "source", None) or cfg.get("api")
                    or options.default_api), log=log, warn=warn, timer=timer)
        not_downloaded = getattr(client, "not_downloaded", None)
        if not_downloaded:
            timer.count_warning("material_ids not in the local data")
            warn(f"{len(not_downloaded)} material_ids are not in the local data "
                 f"folder (download them first): "
                 f"{', '.join(not_downloaded[:MAX_SHOWN_IDS])}"
                 + (" ..." if len(not_downloaded) > MAX_SHOWN_IDS else ""))
        query = lists_to_compute(root, settings, report, stale, log, timer)
        if query:
            nb_report = compute_neighbours(
                root, settings, query_ids=query,
                make_calc=make_calc, log=log, timer=timer)
            report.update(n_materials_in_store=nb_report["n_pool"],
                          n_with_neighbours=nb_report.get("n_with_neighbours", 0))
        if logger is not None:
            logger.info("materials pipeline done", data=report)
            if report.get("n_materials_in_store", 0) <= 1 and report["n_materials"]:
                logger.info("no other material in the feature store: this entry "
                            "has no nearest neighbours yet")
        write_entries(root, settings, make_calc, archives or {}, entry_ids or {},
                      options, logger, timer)
    finally:
        with timer.stage("work_dir_cleanup"):
            work_dir.__exit__(None, None, None)
    return report
