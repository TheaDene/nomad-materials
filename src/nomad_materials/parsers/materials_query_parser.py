"""
MaterialsQueryParser
--------------------
Runs the whole materials pipeline inside NOMAD processing. Drop a small JSON
file named ``*.materials.json`` into an upload:

    {
      "material_ids": ["fh3UBjhUVm4nxzeRd2JJuqw5oXYa", "..."],
      "max_per_material": 200,
      "k": 5,
      "query": {"results.material.structural_type": "bulk"},
      "api": "https://nomad-lab.eu/prod/v1/api/v1"
    }

Only ``material_ids`` is required. ``query`` further filters which entries of
those materials are used; ``api`` is where they are read from (default:
central NOMAD, public data, no token).
``"force_recompute": true`` computes every MBTR again instead of reusing
the ones stored in ``cache_dir`` (e.g. for a clean timing run).

At the end of processing, one INFO log ``pipeline timing summary`` on the
mainfile entry holds all timings; there are no per-stage or per-item timing
logs.

``is_mainfile`` returns the material_ids, so NOMAD creates one child entry
per material_id (stable entry ids: upload + mainfile + material_id). ``parse``
then runs data_processing.materials_db.pipeline.run_pipeline for all of them
at once, converts the result into the structure the .db reader produces, and
fills each child with MaterialsParser._build_entry, so both parsers produce
identical entries.

Nearest neighbours are searched among the material_ids of the same file: a
file with one material_id gives an entry without neighbours; for k
neighbours list at least k + 1 materials.

Updating = reprocessing the upload: NOMAD is queried again, representatives
are re-selected, neighbour lists recomputed. With ``cache_dir`` set on the
entry point, fetched archives and MBTRs are kept between reprocessings, so an
update only does the work for what changed.

Note: this does network calls and real computation inside a parser, which is
fine for test sets of a few hundred materials. Long or large runs belong in
an Action (later).
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from nomad.parsing import MatchingParser

from . import _builder as Builder
from .materials_parser import MaterialsParser

CENTRAL_API = "https://nomad-lab.eu/prod/v1/api/v1"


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


def rows_to_structs(rows: list[dict]) -> dict:
    """pipeline rows -> the ``structs`` dict _builder.read_structures returns
    for an augmented .db (keyed by representative entry_id)."""
    structs = {}
    for r in rows:
        kvp = r["kvp"]
        cell = np.asarray(r["cell"], float)
        frac = np.asarray(r["frac"], float)
        augment = {k: v for k, v in kvp.items()
                   if k not in ("material_id", "representative_entry_id")}
        augment.update(r["data"])                 # source_entry_ids, knn
        structs[kvp["representative_entry_id"]] = {
            "numbers": np.array([Builder._sym_to_z(s) for s in r["symbols"]], int),
            "positions": frac @ cell,             # Angstrom
            "cell": cell,
            "pbc": [True, True, True],
            "natoms": len(r["symbols"]),
            "material_id": kvp["material_id"],
            "augment": augment,
        }
    return structs


class MaterialsQueryParser(MaterialsParser):
    def __init__(self, **kwargs):
        self.cache_dir = kwargs.pop("cache_dir", None)
        self.species = kwargs.pop("species", "observed")
        self.default_api = kwargs.pop("api", None) or CENTRAL_API
        self.make_calc = None          # tests inject a fake MBTR here
        super().__init__(**kwargs)

    # ------------------------------------------------------------------ #
    def is_mainfile(self, filename, mime, buffer, decoded_buffer, compression=None):
        # MatchingParser's checks (file name), NOT the .db logic of the parent
        if not MatchingParser.is_mainfile(self, filename, mime, buffer, decoded_buffer,
                                          compression):
            return False
        cfg = read_config(filename)
        if cfg is None:
            return False
        return sorted(set(cfg["material_ids"]))

    def client(self, cfg: dict):
        from nomad_materials.data_processing.materials_db.nomad_api import NomadClient
        return NomadClient(cfg.get("api") or self.default_api)

    def _work_dir(self, mainfile: str, cfg: dict, logger=None, timer=None):
        """Persistent per config file when cache_dir is set and writable,
        else temporary (a cache problem never fails the processing)."""
        if not self.cache_dir:
            return tempfile.TemporaryDirectory(prefix="nomad-materials-")
        key = hashlib.sha1(str(Path(mainfile).resolve()).encode()).hexdigest()[:16]
        path = Path(self.cache_dir).expanduser() / key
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
                               "running without cache")
            return tempfile.TemporaryDirectory(prefix="nomad-materials-")

        class _Keep:                            # same interface as TemporaryDirectory
            def __enter__(self_):
                return str(path)

            def __exit__(self_, *exc):
                return False
        return _Keep()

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

    def _parse(self, mainfile, logger, child_archives, timer):
        from nomad_materials.data_processing.materials_db.pipeline import (
            EntryMBTR, run_pipeline)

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

        max_per_material = int(cfg.get("max_per_material", 200))
        # "force_recompute": true in the config file = compute every MBTR again
        # (clean timing run, or after a descriptor code change)
        force_recompute = bool(cfg.get("force_recompute", False))
        log(f"materials query max_per_material={max_per_material}"
            + (" force_recompute" if force_recompute else ""))
        # same as `with self._work_dir(...) as work:`, split so that creating
        # and removing the (temporary) directory are timed as stages
        with timer.stage("work_dir", cached=bool(self.cache_dir)):
            work_dir = self._work_dir(mainfile, cfg, logger, timer)
            work = work_dir.__enter__()
        try:
            client = self.client(cfg)
            if hasattr(client, "on_request"):
                client.on_request = self._request_totals(timer)
            rows, meta, report = run_pipeline(
                Path(work), client, ids, query=cfg.get("query"),
                max_per_material=max_per_material,
                k=int(cfg.get("k", 5)), species=cfg.get("species", self.species),
                min_samples=int(cfg.get("min_samples", 10)),
                make_calc=self.make_calc or EntryMBTR,
                source=cfg.get("api") or self.default_api, log=log, warn=warn,
                timer=timer, force_recompute=force_recompute)
        finally:
            with timer.stage("work_dir_cleanup"):
                work_dir.__exit__(None, None, None)
        if logger is not None:
            logger.info("materials pipeline done", data=report)
            if len(rows) == 1:
                logger.info("only one material: nearest neighbours are searched among "
                            "the material_ids of the same file, so there are none")

        with timer.stage("rows_to_structs"):
            structs = rows_to_structs(rows)
            rep_of = {s["material_id"]: eid for eid, s in structs.items()}
            knn_meta = (meta or {}).get("knn") or {}
        children = child_archives or {}
        with timer.stage("write_entries", n_entries=len(children)):
            for mid, child in children.items():
                if mid not in rep_of:
                    timer.count_warning("no usable entries for material_id")
                    if logger is not None:
                        logger.warning(
                            "no usable entries for this material_id in NOMAD "
                            "(none found, or no conventional cell from NOMAD or MatID)",
                            data=dict(material_id=mid))
                    continue
                if self._build_entry_takes_knn():
                    self._build_entry(child, mid, [rep_of[mid]], structs, logger,
                                      knn_meta)
                else:
                    # an older materials_parser.py without the kNN support: the
                    # entry is filled, but without neighbour table and knn_* fields
                    timer.count_warning("materials_parser.py without kNN support")
                    if logger is not None:
                        logger.warning(
                            "materials_parser.py has no kNN support (_build_entry "
                            "without knn_meta); neighbours are not written. Update "
                            "materials_parser.py.")
                    self._build_entry(child, mid, [rep_of[mid]], structs, logger)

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

    def _build_entry_takes_knn(self) -> bool:
        import inspect
        params = inspect.signature(self._build_entry).parameters
        return "knn_meta" in params or len(params) >= 6
