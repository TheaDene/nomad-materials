"""
MaterialsParser
--------------------
Runs the whole materials pipeline inside NOMAD processing. Drop a small JSON
file named ``*.materials.json`` into an upload:

    {
      "material_ids": ["fh3UBjhUVm4nxzeRd2JJuqw5oXYa", "..."],
      "max_per_material": 200,
      "query": {"results.material.structural_type": "bulk"},
      "api": "https://nomad-lab.eu/prod/v1/api/v1"
    }

Only ``material_ids`` is required. ``query`` further filters which entries of
those materials are used; ``api`` is where they are read from (default:
central NOMAD, public data, no token).

With ``source: oasis`` on the entry point, the entries are read from the
NOMAD installation the parser runs in (its search index and archive files,
materials_db/oasis_source.py): e.g. raw files uploaded and parsed in a local
Oasis. ``api`` and ``data_dir`` are then not used.

With ``data_dir`` set on the entry point, everything is read from that local
folder instead (materials_db/local_source.py, written by
materials_db/download.py): no network calls at all, ``api`` is not used, and
``query`` must be the one the folder was downloaded with.
``"force_recompute": true`` computes every MBTR again instead of reusing
the ones stored in ``cache_dir`` (e.g. for a clean timing run).
``"ego_graph_two_hops": true`` draws the neighbours' neighbours in the
nearest-neighbour figure of each entry (default: the k neighbours only).

At the end of processing, one INFO log ``pipeline timing summary`` on the
mainfile entry holds all timings; there are no per-stage or per-item timing
logs.

``is_mainfile`` returns the material_ids, so NOMAD creates one child entry
per material_id (stable entry ids: upload + mainfile + material_id). ``parse``
then runs the three steps of the materials pipeline (layout.py) for them:
pipeline.process_materials (records + MBTRs), neighbours.compute_neighbours
(kNN of these materials) and entries.build_entries (fills the children).

Nearest neighbours are searched among ALL materials processed so far, from
any file, when ``cache_dir`` is set on the entry point: the stores (material
records, MBTRs, neighbour lists, entry locations; layout.MaterialsRoot) live
in ``cache_dir`` and are shared by every *.materials.json. ``cache_dir`` must
therefore be one directory that every processing worker can reach. Without
``cache_dir`` neighbours are only searched among the material_ids of the
same file.

The MBTR species list is fixed (entry point ``species``, default all 118
elements) so that MBTRs of different files are comparable; a ``species`` key
in the config file is ignored. So is ``k``: one k (entry point ``k``) for
every kNN-derived quantity.

Entries written earlier keep their neighbour lists: a material processed
later that is closer than one of their neighbours only shows up in them when
their upload is reprocessed.

Updating = reprocessing the upload: the index is queried again; materials
whose sampled entries and settings did not change keep their record and MBTR
(nothing is fetched for them), neighbour lists are recomputed. Without
``cache_dir`` everything is recomputed.

Note: this does network calls and real computation inside a parser, which is
fine for test sets of a few hundred materials. Long or large runs belong in
an Action (later).
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from nomad.parsing import MatchingParser

CENTRAL_API = "https://nomad-lab.eu/prod/v1/api/v1"

# Matching kwargs understood by nomad.parsing.MatchingParser. We forward only
# these to the base class so that any extra config fields defined on the entry
# point (source, cache_dir, ...) never reach a constructor that does not expect
# them, regardless of the installed NOMAD version.
_MATCHING_KEYS = (
    'mainfile_contents_re', 'mainfile_binary_header', 'mainfile_binary_header_re',
    'mainfile_mime_re', 'mainfile_name_re', 'mainfile_alternative',
    'mainfile_contents_dict', 'supported_compressions', 'domain',
)

# Settings in a *.materials.json (layout.MaterialsSettings fields); the
# entry point fixes the others (species, symmetry engine, entry options).
# k is fixed by the entry point too (one k for every kNN-derived quantity).
CONFIG_SETTINGS = ("max_per_material", "query", "min_samples",
                   "force_recompute", "ego_graph_two_hops")



def read_config(path) -> dict | None:
    """The config dict, or None if the file is not a valid materials config."""
    try:
        cfg = json.loads(Path(path).read_text())
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    ids = cfg.get("material_ids") if isinstance(cfg, dict) else None
    if not (isinstance(ids, list) and ids and all(isinstance(m, str) and m for m in ids)):
        return None
    return cfg


def _child_entry_id(child, material_id: str) -> str | None:
    """entry_id of a child entry: set by NOMAD before parsing; otherwise
    derived the way NOMAD does (upload_id + mainfile + material_id)."""
    md = getattr(child, "metadata", None)
    if md is None:
        return None
    if md.entry_id:
        return md.entry_id
    if md.upload_id and md.mainfile:
        from nomad import utils
        return utils.generate_entry_id(md.upload_id, md.mainfile, material_id)
    return None


DEFAULT_ENTRY_URL = "/apps/materials/{entry_id}"


def _entry_url_of(template: str | None):
    """url_of(entry_id) for the figures' links, from the entry point's
    ``entry_url`` template; None (no links) for an empty template."""
    if not template:
        return None

    def url_of(entry_id: str) -> str:
        return template.format(entry_id=entry_id)
    return url_of


class MaterialsParser(MatchingParser):
    def __init__(self, **kwargs):
        # parser-specific configuration (the entry point's options)
        self.symmetry_engine = kwargs.pop("symmetry_engine", "auto")
        self.knn_descriptor = kwargs.pop("knn_descriptor", "auto")
        self.max_neighbors = int(kwargs.pop("max_neighbors", 0))
        self.store_knn_config = bool(kwargs.pop("store_knn_config", True))
        self.cache_dir = kwargs.pop("cache_dir", None)
        self.species = kwargs.pop("species", "all")
        from nomad_materials.data_processing.materials_db.layout import KNN_K
        self.k = int(kwargs.pop("k", None) or KNN_K)
        self.default_api = kwargs.pop("api", None) or CENTRAL_API
        self.data_dir = kwargs.pop("data_dir", None)
        self.source = kwargs.pop("source", "auto") or "auto"
        self.entry_url = kwargs.pop("entry_url", DEFAULT_ENTRY_URL)
        self.make_calc = None          # tests inject a fake MBTR here
        # everything else MatchingParser understands (the matching regexes,
        # ...) is forwarded; unknown keys from the entry-point dict are dropped
        super().__init__(**{k: v for k, v in kwargs.items() if k in _MATCHING_KEYS})

    # one child entry per material_id: is_mainfile returns the list of keys
    creates_children = True

    # ------------------------------------------------------------------ #
    def is_mainfile(self, filename, mime, buffer, decoded_buffer, compression=None):
        # MatchingParser's checks (file name), then the config content
        if not super().is_mainfile(filename, mime, buffer, decoded_buffer, compression):
            return False
        cfg = read_config(filename)
        if cfg is None:
            return False
        return sorted(set(cfg["material_ids"]))

    def client(self, cfg: dict):
        """Where the material entries are read from: the local data_dir if
        set (no network), else the NOMAD API."""
        source = self.source
        if source == "auto":
            source = "local" if self.data_dir else "api"
        if source == "oasis":
            from nomad_materials.data_processing.materials_db.oasis_source import (
                NomadInternalSource,
            )
            return NomadInternalSource()
        if source == "local":
            if not self.data_dir:
                raise ValueError("source='local' needs data_dir on the entry point")
            from nomad_materials.data_processing.materials_db.local_source import (
                LocalArchiveSource,
            )
            return LocalArchiveSource(self.data_dir)
        if source != "api":
            raise ValueError(f"unknown source {source!r} (auto, api, local, oasis)")
        from nomad_materials.data_processing.materials_db.nomad_api import NomadClient
        return NomadClient(cfg.get("api") or self.default_api)

    @staticmethod
    def _check_local(client, cfg, max_per_material, warn, timer):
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

    def _work_dir(self, mainfile: str, cfg: dict, logger=None, timer=None):
        """(work directory, shared directory or None).

        The work directory (fetched archives) is persistent per config file
        when cache_dir is set and writable, else temporary (a cache problem
        never fails the processing). The shared directory is cache_dir
        itself: the MBTR feature store and the materials registry of all
        files; None without a usable cache_dir (then the store lives in the
        work directory and only holds this file's materials)."""
        if not self.cache_dir:
            if timer is not None:
                timer.count_warning("cache_dir not set")
            if logger is not None:
                logger.warning("cache_dir is not set on the parser entry point: "
                               "nearest neighbours are only searched among the "
                               "material_ids of this file")
            return tempfile.TemporaryDirectory(prefix="nomad-materials-"), None
        shared = Path(self.cache_dir).expanduser()
        key = hashlib.sha1(str(Path(mainfile).resolve()).encode()).hexdigest()[:16]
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
                logger.warning(f"cache_dir {self.cache_dir} is not usable ({exc}); "
                               "running without cache: nearest neighbours are only "
                               "searched among the material_ids of this file")
            return tempfile.TemporaryDirectory(prefix="nomad-materials-"), None

        class _Keep:                            # same interface as TemporaryDirectory
            def __enter__(self_):
                return str(path)

            def __exit__(self_, *exc):
                return False
        return _Keep(), shared

    # ------------------------------------------------------------------ #
    def parse(self, mainfile, archive, logger=None, child_archives=None):
        from nomad_materials.data_processing.materials_db.timing import PipelineTimer

        timer = PipelineTimer()
        try:
            self._parse(mainfile, logger, child_archives, timer)
        finally:
            # also after a failure: the stages that ran are still reported.
            # Timing must never fail the processing.
            try:
                if logger is not None:
                    logger.info("pipeline timing summary", **timer.summary_fields())
            except Exception as exc:  # noqa: BLE001
                if logger is not None:
                    logger.warning("pipeline timing summary failed", error=str(exc))

    def settings(self, cfg: dict):
        """layout.MaterialsSettings from the entry point options and the
        config file (CONFIG_SETTINGS only)."""
        from nomad_materials.data_processing.materials_db.layout import (
            MaterialsSettings,
        )
        return MaterialsSettings.from_dict({
            "species": self.species, "symmetry_engine": self.symmetry_engine,
            "knn_descriptor": self.knn_descriptor, "max_neighbors": self.max_neighbors,
            "store_knn_config": self.store_knn_config, "k": self.k,
            **{key: cfg[key] for key in CONFIG_SETTINGS if key in cfg}})

    def _parse(self, mainfile, logger, child_archives, timer):
        from nomad_materials.data_processing.materials_db.layout import MaterialsRoot
        from nomad_materials.data_processing.materials_db.neighbours import (
            compute_neighbours,
        )
        from nomad_materials.data_processing.materials_db.pipeline import (
            EntryMBTR,
            process_materials,
        )

        with timer.stage("read_config"):
            cfg = read_config(mainfile)
        if cfg is None:
            if logger is not None:
                logger.error("not a valid *.materials.json (needs a material_ids list)")
            return
        ids = sorted(set(cfg["material_ids"]))

        def log(msg):
            if logger is not None:
                logger.info(msg)

        def warn(msg):
            if logger is not None:
                logger.warning(msg)

        settings = self.settings(cfg)
        log(f"materials query max_per_material={settings.max_per_material}"
            + (" force_recompute" if settings.force_recompute else ""))
        if "species" in cfg and cfg["species"] != self.species:
            # a per-file species list would give the file its own feature
            # store, and its materials would never meet those of other files
            timer.count_warning("species in config file ignored")
            warn(f"'species' in the config file is ignored: the species list is "
                 f"fixed by the parser entry point ({self.species!r}) so that "
                 "materials of all files are comparable")
        if "k" in cfg and cfg["k"] != self.k:
            # one k for every kNN-derived quantity of all files
            timer.count_warning("k in config file ignored")
            warn(f"'k' in the config file ({cfg['k']}) is ignored: k is fixed by "
                 f"the parser entry point (k = {self.k}) so that all neighbour "
                 "lists and kNN quantities use the same k")
        make_calc = self.make_calc or EntryMBTR
        # same as `with self._work_dir(...) as work:`, split so that creating
        # and removing the (temporary) directory are timed as stages. The
        # directory stays until the entries are built: without cache_dir the
        # stores live in it.
        with timer.stage("work_dir", cached=bool(self.cache_dir)):
            work_dir, shared = self._work_dir(mainfile, cfg, logger, timer)
            work = work_dir.__enter__()
        try:
            client = self.client(cfg)
            self._check_local(client, cfg, settings.max_per_material, warn, timer)
            if hasattr(client, "on_request"):
                client.on_request = self._request_totals(timer)
            root = MaterialsRoot(shared or Path(work) / "stores")
            stale = self._prune(root, settings, ids, client, make_calc, log, warn,
                                timer) if shared else set()
            report = process_materials(
                client, ids, root, settings, work=Path(work), make_calc=make_calc,
                source=(getattr(client, "source", None) or cfg.get("api")
                        or self.default_api), log=log, warn=warn, timer=timer)
            not_downloaded = getattr(client, "not_downloaded", None)
            if not_downloaded:
                timer.count_warning("material_ids not in the local data")
                warn(f"{len(not_downloaded)} material_ids are not in the local data "
                     f"folder (download them first): {', '.join(not_downloaded[:10])}"
                     + (" ..." if len(not_downloaded) > 10 else ""))
            query = self._lists_to_compute(root, settings, report, stale, log, timer)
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
            self._write_entries(root, settings, make_calc, child_archives, logger, timer)
        finally:
            with timer.stage("work_dir_cleanup"):
                work_dir.__exit__(None, None, None)

    @staticmethod
    def _lists_to_compute(root, settings, report, stale, log, timer) -> set:
        """Materials of this file whose neighbour list must be computed now.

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

    def _prune(self, root, settings, ids, client, make_calc, log, warn, timer):
        """Remove materials whose entry was deleted from the shared stores
        (maintenance.orphaned_materials); returns the materials whose
        neighbour lists must be recomputed. Needs a client that can see the
        installation's index (source 'oasis'); otherwise nothing is pruned."""
        from nomad_materials.data_processing.materials_db.maintenance import (
            orphaned_materials,
            prune_materials,
        )

        exists = getattr(client, "existing_entries", None)
        if exists is None:
            return set()
        with timer.stage("prune") as t:
            orphans = orphaned_materials(root, ids, exists)
            stale = prune_materials(root, settings, orphans, make_calc=make_calc)
            t.update(n_pruned=len(orphans), n_stale_neighbour_lists=len(stale))
        if orphans:
            timer.count_warning("materials pruned from the shared stores")
            warn(f"removed {len(orphans)} material(s) whose entry no longer exists "
                 f"from the shared stores: {', '.join(sorted(orphans)[:10])}"
                 + (" ..." if len(orphans) > 10 else "")
                 + f"; recomputing {len(stale)} neighbour list(s) that named them")
        return stale

    def _write_entries(self, root, settings, make_calc, child_archives, logger, timer):
        from nomad_materials.data_processing.materials_db.entries import (
            build_entries,
        )

        children = child_archives or {}
        entry_ids = {m: _child_entry_id(c, m) for m, c in children.items()}
        result = build_entries(root, settings, children, entry_ids=entry_ids,
                               make_calc=make_calc, url_of=_entry_url_of(self.entry_url), logger=logger,
                               timer=timer)
        for mid in result["no_record"]:
            timer.count_warning("no usable entries for material_id")
            if logger is not None:
                logger.warning(
                    "no usable entries for this material_id in NOMAD "
                    "(none found, or no conventional cell from NOMAD or MatID)",
                    data=dict(material_id=mid))

    @staticmethod
    def _request_totals(timer):
        """Totals per endpoint (requests, hits, bytes, duration) for the timing
        summary; individual requests are not logged."""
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
