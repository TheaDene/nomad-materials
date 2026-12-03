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

The pipeline itself is in materials_db/runner.py (shared with the Action in
nomad_materials/actions); this parser only matches the file, creates the
child entries and hands them to runner.run_materials.

Note: this does network calls and real computation inside a parser, which is
fine for test sets of a few hundred materials. Long or large runs belong in
the Action (nomad_materials/actions, ACTION_PLAN.md).
"""
from __future__ import annotations

from nomad.parsing import MatchingParser

from nomad_materials.data_processing.materials_db import runner
from nomad_materials.data_processing.materials_db.runner import (  # noqa: F401
    CENTRAL_API,
    CONFIG_SETTINGS,
    DEFAULT_ENTRY_URL,
    RunOptions,
    read_config,
)
from nomad_materials.data_processing.materials_db.runner import (
    entry_url_of as _entry_url_of,  # noqa: F401  (kept for the tests)
)

# Matching kwargs understood by nomad.parsing.MatchingParser. We forward only
# these to the base class so that any extra config fields defined on the entry
# point (compute_consensus, ...) never reach a constructor that does not expect
# them, regardless of the installed NOMAD version.
_MATCHING_KEYS = (
    'mainfile_contents_re', 'mainfile_binary_header', 'mainfile_binary_header_re',
    'mainfile_mime_re', 'mainfile_name_re', 'mainfile_alternative',
    'mainfile_contents_dict', 'supported_compressions', 'domain',
)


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


class MaterialsParser(MatchingParser):
    def __init__(self, **kwargs):
        # parser-specific configuration (the entry point's options)
        self.options = RunOptions.from_mapping(kwargs)
        # the options as attributes, as before runner.py existed
        for name in ("symmetry_engine", "knn_descriptor", "max_neighbors",
                     "store_knn_config", "cache_dir", "species", "k", "data_dir",
                     "source", "entry_url"):
            setattr(self, name, getattr(self.options, name))
        self.default_api = self.options.default_api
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
        """Where the material entries are read from (RunOptions.make_client);
        tests replace this method."""
        return self.options.make_client(cfg)

    def settings(self, cfg: dict):
        """layout.MaterialsSettings from the entry point options and the
        config file (CONFIG_SETTINGS only)."""
        return self.options.settings(cfg)

    # ------------------------------------------------------------------ #
    def parse(self, mainfile, archive, logger=None, child_archives=None):
        from nomad_materials.data_processing.materials_db.timing import PipelineTimer

        timer = PipelineTimer()
        try:
            self._parse(mainfile, logger, child_archives, timer)
        finally:
            # also after a failure: the stages that ran are still reported.
            runner.log_timing_summary(logger, timer)

    def _parse(self, mainfile, logger, child_archives, timer):
        with timer.stage("read_config"):
            cfg = read_config(mainfile)
        if cfg is None:
            if logger is not None:
                logger.error("not a valid *.materials.json (needs a material_ids list)")
            return
        children = child_archives or {}
        runner.run_materials(
            self.options, cfg, key=runner.work_key(mainfile),
            make_client=self.client, archives=children,
            entry_ids={m: _child_entry_id(c, m) for m, c in children.items()},
            make_calc=self.make_calc, logger=logger, timer=timer)

    # kept for the tests (tests/test_pipeline_timing.py)
    _request_totals = staticmethod(runner.request_totals)

    # --------------------------------------------------------------------- #
    def _build_entry(self, archive, mid, member_ids, structs, logger,
                     knn_meta=None):
        """Fill ``archive`` from an augmented-.db struct (entries.EntryBuilder;
        used by the dummy-db tests)."""
        from nomad_materials.data_processing.materials_db.entries import (
            EntryBuilder,
        )
        EntryBuilder(self.symmetry_engine, self.knn_descriptor, self.max_neighbors,
                     self.store_knn_config).build_entry(
            archive, mid, member_ids, structs, logger, knn_meta)
